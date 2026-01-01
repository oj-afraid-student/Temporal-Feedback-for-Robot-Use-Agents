"""Shared selection and availability rules for dual-arm measurements."""

ARMS = ('left_arm', 'right_arm')


def valid_index(index):
    return isinstance(index, int) and not isinstance(index, bool) and not index < 0


def find_arm(manager, name):
    matches = [
        (index, robot)
        for index, robot in enumerate(manager.robot_list)
        if getattr(robot, 'arm_name', None) == name
    ]
    return matches[0] if len(matches) == 1 else None


def availability(records):
    states = {record['status'] for record in records}
    if states == {'available'}:
        return 'available'
    if states.intersection(('available', 'partial')):
        return 'partial'
    return 'unavailable'
