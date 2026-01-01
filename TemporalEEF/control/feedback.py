ARMS = ("left", "right")
OPENING_DELTA = 0.15


class Release:
    def __init__(self, opening):
        self.opening = opening
        self.previous = {}

    def observe(self, observation):
        current = {arm: self.opening(observation, arm) for arm in ARMS}
        changes = [
            f"{arm} opening {before:.2f} -> {current[arm]:.2f}"
            for arm, before in self.previous.items()
            if current[arm] - before >= OPENING_DELTA
        ]
        self.previous = current
        if not changes:
            return ""
        note = (", ".join(changes) + ". Compare views before and after release. "
                "Check the settled object's orientation, spacing and alignment against "
                "its neighbors using visible edges. A gap may persist after release. "
                "Preserve completed parts of the task.")
        print("[release]", note, flush=True)
        return note
