"""Keep one method/history live across the MCQ and OpenQA runners of a job."""


class PreparedSession:
    def __init__(self, method):
        self.method = method
        self.history = None
        self.router = None
        self.prepare_calls = 0
        self.reuse_hits = 0
        self.needs_close = False

    def __getattr__(self, name):
        return getattr(self.method, name)

    def prepare(self, history, router=None):
        if self.history is history and self.router is router:
            self.reuse_hits += 1
            return
        self.finish()
        self.needs_close = True
        self.method.prepare(history, router=router)
        self.history, self.router = history, router
        self.prepare_calls += 1

    def close(self):
        # BenchmarkRunner closes at a mode boundary. The job owns the real lease.
        pass

    def finish(self):
        try:
            if self.needs_close:
                self.needs_close = False
                self.method.close()
        finally:
            self.history = self.router = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish()
