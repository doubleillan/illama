"""Incremental token bytes and bounded stop matching for the Python adapters."""
import codecs


class TokenDecoder:
    """Emit only new complete UTF-8 text, preserving the adapters' replacement-tail rule.

    Legacy third-party tokenizers without token_bytes retain their own decode
    semantics. The owned DeepSeek and native tokenizers use the byte path.
    """
    def __init__(self, tokenizer, skip_special_tokens=False):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.special = set(getattr(tokenizer, 'special', {})) if skip_special_tokens else set()
        self.bytes_for = getattr(tokenizer, 'token_bytes', None)
        self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.tail = ''
        self.ids, self.previous = [], ''

    def feed(self, ident):
        if self.bytes_for is None:
            self.ids.append(ident)
            current = self.tokenizer.decode(self.ids, skip_special_tokens=self.skip_special_tokens).rstrip('\ufffd')
            if not current.startswith(self.previous):
                raise ValueError('Tokenizer output was not append-only.')
            delta, self.previous = current[len(self.previous):], current
            return delta
        if ident in self.special:
            return ''
        current = self.tail + self.decoder.decode(self.bytes_for(ident), final=False)
        delta = current.rstrip('\ufffd')
        self.tail = current[len(delta):]
        return delta


class StopMatcher:
    """Inspect only the new text and a possible stop prefix from the previous piece."""
    def __init__(self, stops):
        self.stops = tuple(stops)
        self.keep = max((len(stop) - 1 for stop in self.stops), default=0)
        self.tail = ''
        self.stopped = False

    def feed(self, delta):
        if self.stopped:
            return True
        current = self.tail + delta
        self.stopped = any(stop in current for stop in self.stops)
        self.tail = current[-self.keep:] if self.keep else ''
        return self.stopped


class ContentStopDetector:
    """Match DS41 content stops at the engine-owning PC, excluding reasoning."""
    def __init__(self, tokenizer, stops, thinking=False, keep_special=False):
        self.decoder = TokenDecoder(tokenizer, skip_special_tokens=not keep_special)
        self.matcher = StopMatcher(stops)
        self.start = getattr(tokenizer, 'thinking_start_id', None)
        self.end = getattr(tokenizer, 'thinking_end_id', None)
        self.eos = getattr(tokenizer, 'eos_token_id', None)
        self.thinking = bool(thinking) and self.end is not None
        self.seen = False
        self.saw_reasoning = False
        self.has_content = False

    def feed(self, ident):
        if ident == self.eos:
            return False
        if ident == self.start and not self.seen:
            self.thinking = True
            return False
        if self.thinking:
            if ident == self.end:
                self.thinking = False
            else:
                self.seen = True
                self.saw_reasoning = True
            return False
        self.seen = True
        delta = self.decoder.feed(ident)
        self.has_content = self.has_content or bool(delta.strip())
        return self.matcher.feed(delta)
