"""Small Transformers 5 bridge to LM Format Enforcer's public core API."""
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.tokenenforcer import TokenEnforcer, TokenEnforcerTokenizerData


def tokenizer_data(tokenizer):
    zero = tokenizer.encode('0', add_special_tokens=False)[-1]
    specials = set(tokenizer.all_special_ids)
    regular = []
    for index in sorted(set(tokenizer.get_vocab().values()) - specials):
        after_zero = tokenizer.decode([zero, index], clean_up_tokenization_spaces=False)[1:]
        alone = tokenizer.decode([index], clean_up_tokenization_spaces=False)
        regular.append((index, after_zero, len(after_zero) > len(alone)))
    def decode(tokens):
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False).rstrip('\ufffd')
    return TokenEnforcerTokenizerData(regular, decode, tokenizer.eos_token_id)


def prefix_constraint(data, schema):
    enforcer = TokenEnforcer(data, JsonSchemaParser(schema))
    return lambda batch_id, tokens: enforcer.get_allowed_tokens(tokens.tolist())
