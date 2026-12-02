"""Fail-closed JSON token masks for the native MQ/MKN protocol.

The protocol follows Illama PR #3800 (ncphri, MIT). This adapter keeps the
committed matcher separate from draft lookahead; only emitted tokens commit.
"""
import base64
import importlib.metadata


class GrammarError(ValueError):
    status = 400
    code = 'native_grammar_error'


def library():
    try:
        import llguidance
    except ImportError as exc:
        raise GrammarError('Native JSON grammar requires llguidance==1.9.1.') from exc
    if importlib.metadata.version('llguidance') != '1.9.1':
        raise GrammarError('Native JSON grammar requires the tested llguidance==1.9.1 version.')
    return llguidance


def compile_schema(schema):
    """Reject unsupported semantics instead of weakening the caller's schema."""
    llg = library()
    import jsonschema
    jsonschema.validators.validator_for(schema).check_schema(schema)
    def check(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ('$ref', '$dynamicRef') and (not isinstance(value, str) or not value.startswith('#')):
                    raise GrammarError('Native JSON grammar accepts only local schema references.')
                check(value)
        elif isinstance(node, list):
            for value in node: check(value)
    check(schema)
    try:
        grammar = llg.LLMatcher.grammar_from_json_schema(schema, overrides={'lenient': False, 'coerce_one_of': False})
        error, messages = llg.LLMatcher.validate_grammar_with_warnings(grammar)
        if error or messages:
            raise GrammarError('JSON schema cannot be enforced exactly: ' + '; '.join(messages))
        return grammar
    except GrammarError:
        raise
    except Exception as exc:
        raise GrammarError('JSON schema grammar compilation failed: ' + str(exc)) from exc


class _Tokenizer:
    def __init__(self, tok, eos_ids):
        self.tok = tok
        self.eos_token_id, self.bos_token_id = min(eos_ids), None
        types = getattr(tok, 'token_types', None)
        if not types or len(types) != len(tok.tokens):
            raise GrammarError('Native grammar requires the complete token-type table.')
        self.special_token_ids = [i for i, kind in enumerate(types) if kind in (3, 4)]
        special = set(self.special_token_ids)
        self.tokens = [b'\xff' + text.encode('utf-8') if i in special else tok.token_bytes(i)
                       for i, text in enumerate(tok.tokens)]

    def __call__(self, text):
        if isinstance(text, bytes): text = text.decode('utf-8')
        return self.tok.encode(text, parse_special=False)


class Vocabulary:
    def __init__(self, tok, eos_ids, think_end='</think>'):
        if not eos_ids: raise GrammarError('Native grammar requires model EOS token IDs.')
        self.llg = library()
        self.wrapper = _Tokenizer(tok, eos_ids)
        self.size = len(self.wrapper.tokens)
        if any(t < 0 or t >= self.size for t in eos_ids): raise GrammarError('EOS ID is outside vocabulary.')
        self.eos_ids = frozenset(eos_ids)
        self.tokenizer = self.llg.LLTokenizer(self.llg.TokenizerWrapper(self.wrapper), eos_token=sorted(eos_ids))
        if self.tokenizer.vocab_size != self.size: raise GrammarError('Grammar vocabulary size mismatch.')
        end = tok.encode(think_end, parse_special=True)
        self.think_end = end[0] if len(end) == 1 and end[0] in self.wrapper.special_token_ids else None

    def constraint(self, schema, thinking=False, max_rows=8):
        return Constraint(self, compile_schema(schema), thinking, max_rows)


class Constraint:
    def __init__(self, vocab, grammar, thinking=False, max_rows=8):
        self.vocab, self.armed = vocab, not thinking
        if thinking and vocab.think_end is None:
            raise GrammarError('Thinking JSON requires a single special reasoning-end token.')
        self.max_rows = max_rows
        self.matcher = vocab.llg.LLMatcher(vocab.tokenizer, grammar, log_level=0)
        self._check(self.matcher)
        self.mask_windows = 0
        self.mask_rows = 0

    @staticmethod
    def _check(matcher):
        if matcher.is_error(): raise GrammarError('JSON grammar matcher failed: ' + matcher.get_error())

    def _mask(self, matcher):
        bits = matcher.compute_bitmask()
        self._check(matcher)
        size = ((self.vocab.size + 31) // 32) * 4
        # llguidance 1.9.1 adds a zero word when vocab_size is divisible by 32.
        if len(bits) < size or len(bits) % 4 or any(bits[size:]):
            raise GrammarError('JSON grammar vocabulary mask size mismatch.')
        bits = bits[:size]
        if self.vocab.size % 8:
            bits = bits[:self.vocab.size // 8] + bytes([bits[self.vocab.size // 8] & ((1 << (self.vocab.size % 8)) - 1)]) + bytes(size - self.vocab.size // 8 - 1)
        if not any(bits):
            raise GrammarError('JSON grammar produced an invalid or empty vocabulary mask.')
        return bits

    @staticmethod
    def allowed(bits, token):
        return 0 <= token < len(bits) * 8 and bool(bits[token // 8] & (1 << (token % 8)))

    def reply(self, drafts=()):
        if not self.armed: return 'MF cut=' + str(self.vocab.think_end)
        # A rejected consume permanently poisons llguidance's matcher. Lookahead
        # runs on a copy, so rollback and rejection cannot corrupt committed state.
        probe = self.matcher.deep_copy()
        rows = [self._mask(probe)]
        for token in drafts:
            if len(rows) >= self.max_rows or not self.allowed(rows[-1], token): break
            if not probe.consume_token(token):
                self._check(probe)
                raise GrammarError('Grammar accepted mask token but rejected draft consumption.')
            if probe.is_stopped(): break
            rows.append(self._mask(probe))
        self.mask_windows += 1
        self.mask_rows += len(rows)
        return 'MKN ' + str(len(rows)) + ' ' + ' '.join(base64.b64encode(b).decode('ascii') for b in rows)

    def feed(self, token):
        if not self.armed:
            if token == self.vocab.think_end: self.armed = True
            return
        if not self.matcher.consume_token(token):
            self._check(self.matcher)
            raise GrammarError('Native engine emitted a token outside the JSON grammar.')
        self._check(self.matcher)

