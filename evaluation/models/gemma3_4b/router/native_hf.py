"""Native Idefics3/Gemma3 masks and generation, with cached per-image features.

Keep Gemma's image bidirectionality/sliding attention and Idefics' merger intact.
No LLaVA attention replacement or cross-question KV crop is applied here.
"""
from collections import OrderedDict
import json
import os
from pathlib import Path
import types

from .base import BaseVLMRouter
from .inference_utils import assert_cuda_resident, _chunked_mlp

ROOT=Path(__file__).resolve().parents[1]


def normalize_messages(messages):
    merged=[]
    for message in messages:
        role=message.get('role');content=message.get('content')
        if role not in {'system','user','assistant'} or not isinstance(content,str):
            raise ValueError('Memory extraction needs explicit text-only roles')
        if merged and merged[-1]['role']==role:
            merged[-1]['content']+='\n\n'+content
        else:merged.append({'role':role,'content':content})
    return merged


class NativeHFRouter(BaseVLMRouter):
    def __init__(self,config):
        super().__init__(dict(config))
        self.kind=config['model_type']
        if self.kind not in {'idefics3','gemma3'}:raise ValueError('Unsupported model family')
        if config.get('torch_dtype')!='bfloat16' or config.get('device_map')!={'':0} or config.get('quantization')!='none':
            raise ValueError('Use native BF16, one CUDA device and no quantization')
        self.model_path=Path(os.getenv('VLM_MODEL_PATH') or config['model_path'])
        if not self.model_path.is_absolute():self.model_path=(ROOT/self.model_path).resolve()
        self.max_new_tokens=int(config.get('max_new_tokens',128))
        self._model=self._processor=None
        self._vision_cache=OrderedDict();self._vision_bytes=0
        self._image_expansion=None
        self._last_token_key=None
        self._last_tokens=None

    def _ensure_processor(self):
        if self._processor is not None:return
        from transformers import AutoImageProcessor,AutoTokenizer,Idefics3Processor,Gemma3Processor
        tokenizer=AutoTokenizer.from_pretrained(self.model_path,local_files_only=True,use_fast=True,trust_remote_code=False)
        image_processor=AutoImageProcessor.from_pretrained(self.model_path,local_files_only=True,use_fast=False,trust_remote_code=False)
        template_path=self.model_path/'chat_template.json'
        template=json.loads(template_path.read_text())['chat_template'] if template_path.exists() else tokenizer.chat_template
        if self.kind=='idefics3':
            self._processor=Idefics3Processor(image_processor,tokenizer,chat_template=template,image_seq_len=int(self.config['image_tokens']))
        else:
            self._processor=Gemma3Processor(image_processor,tokenizer,chat_template=template,image_seq_length=int(self.config['image_tokens']))
        image_processor=self._processor.image_processor
        size=int(self.config.get('image_size',364 if self.kind=='idefics3' else 896))
        if self.kind=='idefics3':
            image_processor.do_image_splitting=False
            image_processor.size=image_processor.max_image_size={'longest_edge':size}
            self._processor.image_seq_len=int(self.config['image_tokens'])
        else:
            image_processor.do_pan_and_scan=False
            image_processor.size={'height':size,'width':size}
            self._processor.image_seq_length=int(self.config['image_tokens'])
            tok=self._processor.tokenizer
            self._processor.full_image_sequence='\n\n'+tok.boi_token+tok.image_token*self._processor.image_seq_length+tok.eoi_token+'\n\n'

    def _image_kwargs(self):
        size=int(self.config.get('image_size',364 if self.kind=='idefics3' else 896))
        return {'size':{'longest_edge':size},'max_image_size':{'longest_edge':size}} if self.kind=='idefics3' else {'do_pan_and_scan':False}

    def _ensure_expansion(self):
        self._ensure_processor()
        if self._image_expansion is not None:return
        from PIL import Image
        self._marker=self._processor.image_token if self.kind=='idefics3' else self._processor.boi_token
        self._image_id=self._processor.image_token_id
        # A single-view profile has fixed image-token length regardless of image
        # aspect ratio. Derive its exact expansion through the official processor.
        sample=self._processor(text=self._marker,images=[Image.new('RGB',(16,16),'gray')],
                               return_tensors='pt',add_special_tokens=False,**self._image_kwargs())
        ids=sample['input_ids'][0]
        self._image_expansion=self._processor.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        self._image_tokens=int((ids==self._image_id).sum())
        if self._image_tokens!=int(self.config['image_tokens']):
            raise ValueError('Processor image-token count differs from the explicit experiment profile')

    def context_limit(self):
        from transformers import AutoConfig
        if not hasattr(self,'_native_limit'):
            cfg=AutoConfig.from_pretrained(self.model_path,local_files_only=True,trust_remote_code=False)
            self._native_limit=int(cfg.get_text_config().max_position_embeddings)
        return min(int(self.config['max_context_tokens']),self._native_limit)

    def _ensure_loaded(self):
        if self._model is not None:return
        from benchmark.checkpoint import verify_checkpoint
        verify_checkpoint(self.model_path,self.kind,self.config.get('expected_text_config'))
        import torch
        from transformers import Idefics3ForConditionalGeneration,Gemma3ForConditionalGeneration
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('The production profile requires BF16-capable CUDA')
        free,total=torch.cuda.mem_get_info(0)
        workers=int(os.getenv('VLM_WORKER_COUNT','2'))
        if workers not in (1,2):raise ValueError('Use one or two workers')
        if total<80*2**30 or free<32*2**30:raise RuntimeError('RTX96 worker needs >=80GiB total and >=32GiB free before load')
        torch.cuda.set_per_process_memory_fraction(.44 if workers==2 else .90,0)
        self._ensure_processor()
        cls=Idefics3ForConditionalGeneration if self.kind=='idefics3' else Gemma3ForConditionalGeneration
        self._model=cls.from_pretrained(self.model_path,local_files_only=True,torch_dtype=torch.bfloat16,
            device_map={'':0},attn_implementation='sdpa',low_cpu_mem_usage=True).eval()
        assert_cuda_resident(self._model)
        decoder=self._model.model.text_model if self.kind=='idefics3' else self._model.model.language_model
        for layer in decoder.layers:
            mlp=layer.mlp
            mlp._memory_original_forward=mlp.forward
            mlp._memory_mlp_chunk_size=int(self.config.get('mlp_token_chunk_size',1024))
            mlp.forward=types.MethodType(_chunked_mlp,mlp)
        print(f'{self.kind}: resident BF16 model, {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated',flush=True)

    @staticmethod
    def _literal(text):
        value=str(text)
        markers=['<image>','<start_of_image>','<image_soft_token>','<|begin_of_text|>',
                 '<|start_header_id|>','<|end_header_id|>','<|eot_id|>','<start_of_turn>','<end_of_turn>']
        if any(token in value for token in markers):raise ValueError('Reserved model tokens in input text')
        return value

    def _messages(self,question,memory_text='',image_paths=None,options=None,memory_blocks=None):
        content=[{'type':'text','text':'Answer the question using the provided memory evidence. Be concise and do not invent facts.\nMEMORY:\n'}]
        paths=[]
        def image(path):
            if not Path(path).is_file():raise FileNotFoundError(path)
            paths.append(str(path));content.append({'type':'image'})
        if memory_blocks:
            for block in memory_blocks:
                if block['type']=='image':image(block['path'])
                elif block['type']=='text':content.append({'type':'text','text':self._literal(block.get('text',''))+'\n'})
                else:raise ValueError('Unknown memory block type')
        else:
            for path in image_paths or []:image(path)
            content.append({'type':'text','text':self._literal(memory_text)})
        question_text='\nQUESTION:\n'+self._literal(question)
        if options:
            entries=options.items() if isinstance(options,dict) else zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',options)
            question_text+='\nOPTIONS:\n'+'\n'.join(f'{key}. {self._literal(value)}' for key,value in entries)
            question_text+='\nReturn only the option letter.'
        content.append({'type':'text','text':question_text})
        return [{'role':'user','content':content}],paths

    def _tokens(self,messages,paths):
        self._ensure_expansion()
        rendered=self._processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        if rendered.count(self._marker)!=len(paths):raise ValueError('Image placeholder count mismatch')
        expanded=rendered.replace(self._marker,self._image_expansion)
        # Context fitting and generation often tokenize the exact same prompt.
        # Cache one CPU tokenization only; never reuse generated answers or KV.
        token_key=(expanded,self.kind,self._image_id,self._image_tokens)
        if token_key==self._last_token_key:
            return {key:value.clone() for key,value in self._last_tokens.items()}
        tokens=self._processor.tokenizer(expanded,return_tensors='pt',add_special_tokens=False,truncation=False)
        tokens={k:v for k,v in tokens.items() if k in {'input_ids','attention_mask'}}
        image_mask=tokens['input_ids']==self._image_id
        if int(image_mask.sum())!=self._image_tokens*len(paths):raise ValueError('Expanded image-token count mismatch')
        if self.kind=='gemma3':tokens['token_type_ids']=image_mask.long()
        self._last_token_key=token_key
        self._last_tokens={key:value.clone() for key,value in tokens.items()}
        return tokens

    def count_context(self,qa,context):
        messages,paths=self._messages(qa.question,context.text,context.images,qa.options,context.blocks)
        return int(self._tokens(messages,paths)['input_ids'].shape[1])

    def _image_features(self,path):
        import torch
        from PIL import Image
        path=Path(path).resolve();stat=path.stat()
        key=(str(path),stat.st_size,stat.st_mtime_ns,self.config['vision_profile'])
        if key in self._vision_cache:
            value=self._vision_cache.pop(key);self._vision_cache[key]=value
            return value
        with Image.open(path) as original:image=original.convert('RGB')
        data=self._processor(text=self._marker,images=[image],return_tensors='pt',
                             add_special_tokens=False,**self._image_kwargs())
        if int((data['input_ids']==self._image_id).sum())!=self._image_tokens:
            raise ValueError('Variable image expansion is unsupported by this explicit single-view profile')
        parameter=next(self._model.parameters())
        pixels=data['pixel_values'].to(device=parameter.device,dtype=parameter.dtype)
        if self.kind=='idefics3':
            mask=data.get('pixel_attention_mask')
            features=self._model.get_image_features(pixels,None if mask is None else mask.to(parameter.device))
        else:features=self._model.get_image_features(pixels)
        if features.shape[0]!=1 or features.shape[1]!=self._image_tokens:
            raise ValueError('Unexpected single-image feature shape')
        features=features.detach()
        size=features.numel()*features.element_size();limit=int(self.config.get('vision_cache_mib',1024))*2**20
        if size<=limit:
            while self._vision_cache and self._vision_bytes+size>limit:
                _,old=self._vision_cache.popitem(last=False);self._vision_bytes-=old.numel()*old.element_size()
            self._vision_cache[key]=features;self._vision_bytes+=size
        return features

    def _model_inputs(self,tokens,paths):
        import torch
        device=next(self._model.parameters()).device
        inputs={key:value.to(device) for key,value in tokens.items()}
        if not paths:return inputs
        features=torch.cat([self._image_features(path) for path in paths],dim=0)
        if self.kind=='idefics3':
            inputs['image_hidden_states']=features
        else:
            # Native Gemma supports inputs_embeds in generate. Keep input_ids
            # for decoding bookkeeping and token_type_ids for image-block masks.
            ids=inputs['input_ids'];embed_ids=ids.clone()
            vocab=self._model.get_input_embeddings().num_embeddings
            if self._image_id>=vocab:embed_ids[ids==self._image_id]=0
            embeds=self._model.get_input_embeddings()(embed_ids)
            mask=(ids==self._image_id).unsqueeze(-1).expand_as(embeds)
            if int(mask.sum())!=features.numel():raise ValueError('Image feature/token count mismatch')
            inputs['inputs_embeds']=embeds.masked_scatter(mask,features.to(embeds))
        return inputs

    def _run(self,messages,paths,max_new_tokens,json_schema=None):
        import torch
        tokens=self._tokens(messages,paths);n=tokens['input_ids'].shape[1]
        if n+max_new_tokens>self.context_limit():
            raise ValueError(f'Input {n}+output {max_new_tokens} exceeds fixed context window; no question truncation')
        self._ensure_loaded()
        kwargs={}
        if json_schema is not None:
            from .json_constraint import tokenizer_data,prefix_constraint
            if not hasattr(self,'_memory_tokenizer_data'):
                self._memory_tokenizer_data=tokenizer_data(self._processor.tokenizer)
            kwargs['prefix_allowed_tokens_fn']=prefix_constraint(self._memory_tokenizer_data,json_schema)
        with torch.inference_mode():
            inputs=self._model_inputs(tokens,paths)
            output=self._model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,
                                        use_cache=True,logits_to_keep=1,**kwargs)
        return self._processor.tokenizer.decode(output[0,n:],skip_special_tokens=True).strip()

    def generate(self,question,memory_text='',image_paths=None,options=None,memory_blocks=None):
        messages,paths=self._messages(question,memory_text,image_paths,options,memory_blocks)
        return self._run(messages,paths,self.max_new_tokens)

    def generate_auxiliary(self,text,image_paths=None,max_new_tokens=80):
        paths=list(image_paths or [])
        for path in paths:
            if not Path(path).is_file():raise FileNotFoundError(path)
        content=[{'type':'image'} for _ in paths]+[{'type':'text','text':self._literal(text)}]
        return self._run([{'role':'user','content':content}],paths,max_new_tokens)

    def generate_text_messages(self,messages,max_new_tokens=1536,json_schema=None):
        normalized=normalize_messages(messages)
        structured=[{'role':m['role'],'content':[{'type':'text','text':self._literal(m['content'])}]} for m in normalized]
        return self._run(structured,[],max_new_tokens,json_schema)

    def release_after_request(self,request_index):
        pass
