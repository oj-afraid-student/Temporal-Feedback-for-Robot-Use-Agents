from dataclasses import dataclass, replace
from typing import Optional

from .execution import PendingMotion
from .feedback import Release

CAMERA_ORDER = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
INSTRUCTIONS = """Operate the two ARX X5 arms in a sequence of short moves.
At each observation, locate the target in the head and wrist views. Use camera
calibration and predicted depth to check distances. Compare measured fingers
and contact with the commanded grip before assuming an object moved with you.
Coding tools can inspect the frames and save calculations for this episode.

Finish each decision with one move_eef call. Choose only the fields to update
from the 14 grasp-point dimensions. Give absolute targets in world coordinates.
Joint angles are for reference. Only robot controls advance simulation time.

The planner sends up to 20 controls per decision. A late jaw command may never
run. Check the execution counts and measured pose before continuing. Replan
from current evidence within the remaining control budget. Decisions are unlimited.

"""



def instructions(guide, docs):
    return INSTRUCTIONS + guide + '\n\nEmbodiment notes:\n' + docs.strip()


@dataclass
class Episode:
    feedback: Release
    readings: str = ''
    pending: Optional[PendingMotion] = None
    report: Optional[str] = None

    def describe(self, observation, observer, render):
        if set(observation.images) != set(CAMERA_ORDER):
            raise ValueError(f'Expected {CAMERA_ORDER}, received {tuple(observation.images)}')

        # Enrich raw frames before passing RGB to the inherited message encoder.
        self.readings, depth = observer.enrich(observation)
        views = {camera: observation.images[camera][..., :3] for camera in CAMERA_ORDER}
        frame = replace(observation, images=views)
        message = render(frame)
        content = message['content']
        content.extend(depth)

        for note in (self.feedback.observe(frame), self.report):
            if note:
                content[0]['text'] += '\n' + note
        self.report = None
        return message

    def require_idle(self):
        if self.pending is not None:
            raise RuntimeError('Waiting for the simulator to acknowledge the last move')

    def offer(self, outcome, goals):
        offered, self.pending = PendingMotion.offer(outcome, goals)
        return offered

    def record_execution(self, played):
        goals, self.report = self.pending.reconcile(played)
        self.pending = None
        return goals
