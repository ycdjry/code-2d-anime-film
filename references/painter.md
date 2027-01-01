# 背景：让本地模型画，画一次用几次

写 `briefs.py`、修画、或要画里出现特定布局时读这一篇。

## 一份画稿怎么写

视角 + 地面和主体 + 由近到远的每一层 + 光从哪来 + 颜色 + 情绪，再接固定的 `STYLE`。照样片的两份改。

- `STYLE` 全片同一句，整部片子才像一个人画的。"no outlines" 不能删：没有它会变成描线的绘本，角色就跳不出来了。
- 换画风就换这一句，角色那边同时写 `SUN = hand(.., lit("画名"))`，浅色的画再写 `DARK = .25`，影子才不脏。三种都试过，样子见 [`styles.jpg`](styles.jpg)：
  - 水彩绘本，`hand("water", ..)`：`Children's picture-book illustration in transparent watercolour on rough white cotton paper, painted to all four edges, soft wet edges, blooms and granulating pigment, pale airy colours, much white paper left open, no outlines.`
  - 水墨，`hand("wash", ..)`：`Traditional East Asian ink wash painting on pale warm rice paper, a few wet brush strokes, black ink thinned to many greys, large areas of bare paper as mist and sky, only a little muted green and ochre, no outlines, no seals, no calligraphy.`
  - 平涂海报，`hand("flat", ..)`：`Mid-century travel poster in flat matte gouache, large simple shapes with clean edges, few colours, no gradients, no outlines, slight dry-brush texture where two shapes meet. The scene runs on past every side of the picture.`
- 角色要站的地方写 **"open and empty"**，否则模型会往那儿放树、石头或人。室内和桌面照这两句写，一次就成：
  `Interior of .., seen from standing height. A wide wooden floor, open and empty, fills the bottom third of the picture.`
  `A broad wooden windowsill, seen slightly from above, fills the bottom quarter of the picture, completely open and empty, nothing stands on it.`
- 不写工作室、画家、作品的名字。写出你喜欢它的哪一点（不透明水粉、小笔触堆出的树叶、发蓝的影子），效果更准，也不仿冒别人。
- 太阳固定在左上（"lit from the upper left"），和 `cel.LIGHT` 的预设一致。换方向就两边一起换。
- 地平线、地面占多少写成分数（"the bottom quarter"），但只准个大概：写四分之一，多半给 14–18%。要准，就把第一稿拉伸、搬到位，存成 `xx_layout.png` 当底图：`init="xx_layout.png", noise=[.5, .3]`。只差十几像素，直接平移裁切，不用重画。
- 换种子只会小改。不满意就改词，别抽卡。
- 要巨大感：远处放**普通大小**的树和屋顶，主体周围加雾，树干写 "slender"。近处放大树，巨人立刻变成三米高。
- 同一句话画出来的蓝也不会一样。几张画放在一起看，不齐就用 `light.alike(这张, 那张)` 或 `light.night` 的两个系数校到同一个蓝。
- 写“灯没开”“窗是黑的”它常常不听。同一扇窗的亮和暗自己做：`comp.patch` 圈出玻璃，压暗或染暖（`lantern-whale/cuts.py` 的 `C04.place`）。
- 同一栋房子画两张，长得不会一样。要么同一张画剪两次，要么换个角度让人认不出。
- 画不出来的视角（正俯视、正仰视、密密麻麻的树冠）：改镜头去迁就画，或自己拼一张色块布局再重绘（见下）。低头看桌子、看手里的东西不用另画：镜头写 `DOWN = 38`、`BLUR = 6`。
- 画稿的宽高跟着 `comp.py` 里的 `W, H` 走，竖屏自动竖着画，词里加一句 `Tall upright view`。

## 时间

| 做什么 | 4 核 CPU，没有显卡 |
| --- | --- |
| 下载模型 15 GB，只有第一次 | 云端机器 1–5 分钟；匿名下载被限速就设 `HF_TOKEN` 再跑一次 `setup.sh` |
| 画家开工：读新词、装模型 | 约半分钟，占 9 GB 内存，画完队列自己退出 |
| 1152×640 一张 | 单独跑约 2 分钟；处理器没有 `amx`（`lscpu` 里看）约 9 分钟。一共 6 步，`work/painter.log` 有每步秒数 |
| 1920×1088 一张 | 四倍时间，**不值得**：`film.bg()` 放大时会把笔触边缘找回来，看不出差别 |
| 旁边同时在画角色 | 实测一步 63 秒变 256 秒，画角色也慢。一两张无所谓，五张以上就分两台机器，或者先等画完 |

6 步、8 位权重都是并排比过的：和官方建议的 9 步、完整权重看不出差别。换别的模型先算内存：权重装不下时，每一步都会从硬盘重读，慢五到十倍，看上去却像是抢核。

有别的画图工具（显卡、接口、画师）也可以：16:9 的图放进 `paint/名字.png` 就能用，但全片必须出自同一个工具、同一句 `STYLE`。

开工第一件事是把全片画稿排进队列（`briefs.py`），让它在后台画，同时去建角色、排镜头：没画完的画，`film.py still` 会先用素色底代替，不用等。整片的 `run.py` 等画完再开；非要同时跑也行，它会按剩下的内存少开几个进程，别再手动多开。

一张画别只用一次：剪一角、放大、虚化就是特写的背景（`LOOK`、`BLUR`）；乘一个颜色就是同一个地方的傍晚或夜里（`TINT`），《狐狸尾巴》的大树、雪地都是这样一张当两张用；草地剪切变形就是另一镜的前景（样片 `C03.ground`）。横摇、跟拍的镜头画宽一点：1536×640。

**画到了要回头看一遍静帧**：素色底上看不出边界、窗户和路，人可能正站在墙里。多半要用 `film.py grid` 重量一遍，`AT`、`M` 和走的路线都会变，所以先画这一镜的背景，再细抠动作。

## 在画上重画：`init` + `noise`

`noise` 是每一步剩下的噪声，决定改多少：

| noise | 结果 |
| --- | --- |
| `[.42, .2]` | 把贴上去的东西融成一张画（角色与植物的合成底图） |
| `[.5, .3]` | 布局不动，细节重画 |
| `[.65, .5, .3]` | 布局大致在，东西会变样 |

- 必须有特定布局时：用 cv2 画粗色块（或几千个小树冠），`init` 给它，`noise` 从 `.65` 起。
- 不要对已经满意的画再"精修"一遍，只会变软。
- 不要用它画角色。超过 `.6` 就会给角色加窗户、改零件，而且每一帧都不一样。

## 修画

先用 `film.py grid 名字` 读坐标，再：

- `cover`：几像素到几十像素的白点、杂线、角落里像签名的笔触，马上补好。
- `clone`：仿制图章，从画的别处搬一块圆的盖上，色调自动对齐，也是马上好。水、天、墙、树叶里多出来的东西先试它。
- `redo` → 等两三分钟 → `paste`：画家只在圈里重画，会接上四周的墙、岸线和倒影。圈要紧贴着错的地方，圈进去的都会变；`briefs.py` 里那句话还提到这件东西，就先改掉，不然它又画回来。

原画留在 `paint/raw/`。**画要提交到仓库**：代码能重跑出其他一切，只有画换台机器就不一样了。

## 画和角色拼起来

- 地面线用 `film.py grid 名字 x,y x,y …` 量，眼睛估会差 20 像素左右，脚就悬空或陷进去。
- 量出的地平线和落脚点写进 `Scene` 的 `HORIZON`、`AT`、`EDGE`，影子、脚边的暗、盖回脚前的草就都有了。自己写 `shoot` 时用 `comp.stand(画, *cel(..), xs, ys)`。少了它，再好的角色也是浮着的贴纸。
- 赛璐璐画的草要染成画里草的颜色（样片 `GREEN`），而且只放在最近处并稍微虚化。

## 派给另一台机器上的画师

写好 `briefs.py`，推到一个分支，再开会话，把尖括号里的换掉：

> 你是这部手绘动画的画师，只管背景。拉取分支 <分支>，按 skill `code-2d-anime-film` 的 `references/painter.md` 做：`setup.sh <项目>` 装好工具，在 `<项目>/studio` 里 `./py briefs.py` 画完全部画稿。每张画好就打开看：有没有多出来的人、字、签名；该空的地面空不空；光是不是从左上来；和前几张的颜色合不合得来。不对就改词重画，一张最多三次。每成一张就提交 `studio/paint/`，推到同一个分支。别的文件不要动。全部画完，用几句话报告哪张你不满意、为什么。

画没到之前，镜头照样用素色底排；到了就 `git pull`，照上面说的重量、重看一遍。
