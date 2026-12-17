"""One person's connections, brought together: the phone that records and the computer where the text is wanted.

The computer names a target (a box, with its language) and keeps it as long as it is connected; the phone records for
whatever the target is at that moment, and every connection of the person is told what comes of it. Everything here
runs in the one event loop, so nothing needs a lock.
"""
import time
from collections import deque

KEEP_SECONDS = 180

_rooms = {}


class Room:
    def __init__(self):
        self.members, self.target, self.owner = set(), None, None
        # The last texts: a computer whose connection broke off names its target again and gets those it missed.
        self.finals = deque(maxlen=60)

    def tell(self, **event):
        if event["type"] == "final":
            self.finals.append((time.monotonic(), event))
        for member in list(self.members):
            member.send(**event)

    def aim(self, owner, target):
        """A target, or None when it is given up; the newest one counts, whoever named it."""
        if target is None and owner is not self.owner:
            return
        known = target and self.target and target["id"] == self.target["id"]
        self.target, self.owner = target, owner if target else None
        if not known:
            self.tell(type="target", target=target)
        if target:
            for at, event in list(self.finals):
                if event["target"] == target["id"] and time.monotonic() - at < KEEP_SECONDS:
                    owner.send(**event)


def enter(name, member):
    room = _rooms.setdefault(name, Room())
    room.members.add(member)
    return room


def leave(name, member):
    room = _rooms[name]
    room.members.discard(member)
    room.aim(member, None)
    # An empty room stays for its last texts; the next one to leave any room clears those that are old.
    for other, kept in list(_rooms.items()):
        if not kept.members and not any(time.monotonic() - at < KEEP_SECONDS for at, _ in kept.finals):
            del _rooms[other]
