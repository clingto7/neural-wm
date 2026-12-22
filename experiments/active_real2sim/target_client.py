"""Public synchronous JSONL client. Only the two protocol streams are needed."""
import json


class TargetClient:
    def __init__(self, replies, requests):
        self.replies = replies
        self.requests = requests

    def call(self, op, **fields):
        """One request, one reply. Never retry a potentially executed motion."""
        request = json.dumps(dict(op=op, **fields), allow_nan=False)
        print(request, file=self.requests, flush=True)
        line = self.replies.readline()
        if not line:
            raise EOFError("target session ended")
        reply = json.loads(line)
        if not isinstance(reply, dict):
            raise ValueError("invalid target reply")
        return reply
