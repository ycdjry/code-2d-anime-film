# 人（`people.py`，样子见 [`people.jpg`](people.jpg)）

**先别画。** 静帧还过得去，一动就露馅：身子像橱窗模特，脸不会演，手像手套，停下来就僵。做过五部有人的片子，用户的判词是 disaster。没有哪种摆法救得回来，别再花时间修。

先试这三条：

1. 换成动物来演，戏一点不用改。
2. 人不出场，让他的东西和他要去的地方替他演。
3. 人只当风景里的一个小点：不到画面高的六分之一，背影或侧影，一两秒。

用户听过上面这些，还是点名要人当主角，才往下读。

## 怎么用

六个现成的：GIRL BOY WOMAN MAN GRANNY GRANDPA，改几个数就是另一个人。`./py film.py sheet girl noon` 看四面、脸和每个姿势。两个样例：`assets/girl-hat/` 三镜 12 秒，脸、帽子被风吹走；`assets/umbrella/` 六镜 24 秒，两个人同打一把伞，踩着歌走、搂着、摸头。

```python
# cast.py
from geo import *; from people import *
def nana(): return person("nana", **dict(GRANNY, top=("coat", (120, 104, 92)), hair=("bun", (226, 222, 220)), glasses=(70, 60, 60)))
def straw(): return hat("straw", r=nana())                                   # "straw" 草帽，"cap" 鸭舌帽；戴上以后头发自动压进去

# cuts.py，LAYERS = "nana straw"。动物和人的动作同名，一部片子里都有，就 import people，写 people.gait
from people import POSES, add, change, gait, on, reach
p = gait(t, "walk", 1.5, heading=90, stop=1.2, to=(0, 0, 0))                 # walk run sneak；1.5 是身高，和 person 的 size 一样；stop 之后 0.6 秒才站定
p = change(p, dict(POSES["wave"], turn=(0, 0, 40)), (t - 1.8) / .6)          # stand sit floor kneel crouch sleep wave point hold cheer bow think hide call
p = add(p, head=(-12, 0, 0), smile=.6, hand_R=(.05 * math.sin(t * 11), 0, 0))
st.pose("nana", p); st.pose("nana", reach(st.cast["nana"], p, "R", (.4, -.3, .9), ease((t - 3) / .5)))   # 手伸到世界里的这一点：拿、按、牵、端到嘴边，肘自己放对
st.pose("straw", on(st.cast["nana"]))
st.pose("cup", dict(at=st.at(*st.cast["nana"].palm["R"], "nana"), turn=(-30, 0, 0)))                     # 手里的东西；她的嘴在 st.at(*st.cast["nana"].mouth, "nana")
```

- 头发 short bob long pony braids bun crown（秃顶留一圈）none；上衣 shirt sweater dress coat；下身 trousers shorts skirt；还有 `heads` 几头身、`build` 胖瘦、`beard`、`scarf`、`socks`。老人靠 `age`、`stoop`：脖子短、头往前探、两腮满、眼角垂、头发往后梳、有皱纹；光换白头发，是年轻人戴假发。
- 身子：`pelvis` `torso` `neck` `head`＝（低头，歪，转向自己左边）；`hips` 整个人移动；`hand_L` `hand_R` 离垂下的位置多远（向自己左边，向后，向上）；`palm` 转手腕，`grip` -1 张开 1 握拳；`feet` 两只脚。左右反了用 `mirror`。
- 脸：`smile` -1 到 1，`mouth` 张开，`eyes` `brow` `wide` `look` `tear` `glad` 和动物一样，`blush` 脸红。

## 让它少出丑

- 远一点、侧一点、短一点。正脸顶满画面、长时间盯着手、两个人面对面站着不动，都撑不住。戏重的时候把头往镜头转二十来度（往右走 `head=(.., -24)`，往左走是正数），情绪靠头的角度、肩、停顿。
- 一个姿势别停过一秒：换重心、转头、眨眼，衣角在动。
- 两个人挨着：让两边的手 `reach` 到同一点，够不着是站远了；拥抱是一个 `kneel` 或弯腰，各自把手 `reach` 到对方背后。手要从对方身前过，就站前半步。举着东西的手别停在自己肩前，`reach(.., elbow=(1, .3, -.6))` 肘也朝外。写在 `LAYERS` 的同一串里。
- 群众：同一个人换头发、衣服颜色、身高，再错开步子的相位（`phase=`）。
- 条纹、湿肩膀这类衣服上的花样用 `label.py` 的 `dye`、`wet`。
