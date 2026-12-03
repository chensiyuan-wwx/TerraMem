from pathlib import Path
class PromptMixin:
    @staticmethod
    def _literal(text):
            value=str(text)
            if any(t in value for t in ['<image>','<video>','<|im_start|>','<|im_end|>']):
                raise ValueError('Reserved model tokens in input text')
            return value
    def _build_prompt(self, question, memory_text='', image_paths=None, options=None, memory_blocks=None):
            parts=['Answer the question using the provided memory evidence. Be concise and do not invent facts.', '\nMEMORY:\n']
            paths=[]
            def image(path):
                if not Path(path).is_file():raise FileNotFoundError(path)
                paths.append(str(path));parts.append(f'\nImage-{len(paths)}: <image>\n')
            if memory_blocks:
                for block in memory_blocks:
                    if block['type']=='image':image(block['path'])
                    elif block['type']=='text':parts.append(self._literal(block.get('text',''))+'\n')
                    else:raise ValueError('Unknown memory block type')
            else:
                for path in image_paths or []:image(path)
                parts.append(self._literal(memory_text))
            parts.append('\nQUESTION:\n'+self._literal(question))
            if options:
                entries=options.items() if isinstance(options,dict) else zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',options)
                parts.append('\nOPTIONS:\n'+'\n'.join(f'{k}. {self._literal(v)}' for k,v in entries))
                parts.append('Return only the option letter.')
            return '\n'.join(parts),paths
