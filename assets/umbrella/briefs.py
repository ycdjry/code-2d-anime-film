"""What the background painter is asked for.  python briefs.py hill valley   queues these (no names: all of them) and starts the painter in the background.

One brief = view + what stands where, near to far + light and its direction + palette + mood. STYLE is added to every one,
so the whole film looks painted by one hand. Leave room where the character will stand: say "open and empty"."""

import sys
from comp import H, W

STYLE = " Hand-painted background art from a 1990s Japanese animated feature film, opaque poster colour on paper, no outlines, no characters, no people, no animals. Foliage built from many small brush dabs, visible brushwork, natural colour variation, soft misty depth."


def brief(text, seed, w=1152 if W > H else 640, h=640 if W > H else 1152, style=STYLE, **k):
    return dict(prompt=text + style, seed=seed, w=w, h=h, **k)


RAIN = " Steady summer rain under a low pale grey sky, soft even light from the upper left, wet surfaces with pale reflections, distance fading into mist. Cool sage green, blue grey and muted earth, quiet and tender."
BRIEFS = {
    "station": brief(
        "Eye-level view across a country road at a lonely rural bus stop in the south of China. A wide strip of wet pale gravel and packed earth, completely open and empty, fills the bottom quarter of the picture. Just behind it one narrow wet grey asphalt road runs perfectly level straight across the whole picture from the left edge to the right edge, open and empty. Beyond the road a low grassy verge, then flooded rice paddies with young green rice, a few slender trees, a small cluster of grey tiled farmhouses far away, and soft wooded hills dissolving in mist. The horizon lies a little above the middle of the picture." + RAIN,
        5,
    ),
    "road": brief(
        "Eye-level view along a country lane that comes straight towards us from the distance. The wide lane of wet pale packed earth, open and empty, fills the whole bottom of the picture and narrows to a point in the middle of the horizon. On both sides green grassy banks and flooded rice paddies with young green rice, one old broadleaf tree at the left in the middle distance, low wooded hills dissolving in mist. The horizon lies exactly across the middle of the picture." + RAIN,
        11,
    ),
    "home": brief(
        "Eye-level view along a wet village lane that leads away from us to a small old farmhouse at its end. The lane of wet pale packed earth, open and empty, fills the bottom third of the picture and runs away in the middle towards the house. The farmhouse has white walls and a grey tiled roof, a warm orange light glows in its window and open doorway, thin smoke rises from the chimney. Low stone walls, vegetable plots, bamboo and round broadleaf trees on both sides, wooded hills dissolving in mist behind. Early evening." + RAIN,
        4,
    ),
}


if __name__ == "__main__":
    from run import paint

    paint(BRIEFS, *sys.argv[1:])
