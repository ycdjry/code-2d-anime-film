# code-2d-anime-film

A Claude skill that makes hand-drawn-looking animated shorts with code: painted backgrounds, inked and flat-coloured characters drawn on twos, original music and sound. Tell it a story, get an mp4 and a page that plays offline.

![Four stills from The Fox's Tail](docs/fox-tail.jpg)

*Stills from "The Fox's Tail", 4½ minutes, 55 shots.*

- **Runs on 4 CPU cores and 16 GB of memory.** No GPU, no paid API, no video model.
- **Code draws** the characters, motion, smoke, water, light, music and sound. **A local open image model paints** the backgrounds.
- **Good at** landscapes, weather, vehicles, objects and animals. **Bad at people**: they move like shop-window dolls, so it tells human stories with animals or objects instead.
- Four looks: anime cel, watercolour, ink wash, flat poster.

## Install

```bash
git clone https://github.com/ycdjry/code-2d-anime-film ~/.claude/skills/code-2d-anime-film
```

The first run downloads the picture model (15 GB) and needs 20 GB of disk, on Linux or macOS. Then just ask:

> Make a short hand-drawn animation: a whale made of paper lanterns swims over a snowy mountain town at night and leaves a small lamp outside one window.

That sentence became this 18-second film, made in 87 minutes by an agent that had only this skill to read:

![Four stills from The Lantern Whale](docs/lantern-whale.jpg)

The notes are in Chinese, which Claude reads fine; the code comments are in English.

---

## 中文

一个给 Claude 用的 skill：说出你想要的故事，得到一部水粉背景、描线平涂、有配乐音效的动画短片，一个 mp4，加一个能离线播放的网页。横屏竖屏都行，也能用你自己的歌和旁白。4 核 16 GB 的机器就够，不用显卡，不用付费接口。

**拿手的是风景、天气、车船、器物和动物；人画不好**，一动就像橱窗模特。人的故事会换成动物来演，或者让他的东西替他演。

四种画风，换起来只改两处：

![赛璐璐、水彩绘本、水墨、平涂海报](references/styles.jpg)

动物是现成的：

![现成的动物](references/animals.jpg)

特效抄来就用：

![现成的特效](references/effects.jpg)

《红叶》，13 秒，另一个 agent 只读这个 skill，78 分钟做完：

![《红叶》的四张静帧](docs/red-leaf.jpg)

| 看什么 | 在哪 |
| --- | --- |
| 流程和踩坑表 | [`SKILL.md`](SKILL.md) |
| 背景怎么画、角色怎么造、特效、声音 | [`references/`](references) |
| 引擎和五个样例的源码 | [`assets/`](assets) |
