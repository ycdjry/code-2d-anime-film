# 引擎速查：造角色、排镜头、合成

建角色和写 `cuts.py` 之前读。函数的参数写在各文件的注释里，这里只讲怎么选、怎么不出错。

- **你来写**：`briefs.py` 画稿，`cast.py` 角色，`cuts.py` 镜头，`score.py` 音乐，`sound.py` 音效。现有内容是蜗牛样片，读懂再换掉。镜头多就按场次分成 `cuts_a.py`、`cuts_b.py`，成片顺序就是文件名的顺序。
- **另外几个样例**，挑和你最像的读，要跑就把里面的文件盖到 `studio/` 上：`assets/lantern-whale/` 四镜 18 秒，夜景、会发光的角色、跟拍、道具换手，自己写的配乐；`assets/fox-robin/` 一镜 6 秒，动物；`assets/umbrella/` 六镜 24 秒，主角是人，别学，要看的是踩着用户的歌切、雨、湿路和倒影、开过来的公交车和车灯、站牌。
- **引擎，一般不动**：scene 镜头底座，geo 造型，rig 关节，animals / birds 动物，people 人，label 字和图案，stage 布景和物理，passes 取数据，cel 描线上色，comp 合成，light 夜景和灯，fx / recipes 特效，plants 植物，motion 节奏，film / run 画和拍，check 检查，midi / foley / record 声音，build 打包。

## 最小的一部片子

```python
# cast.py
from geo import *
from rig import Puppet, rot
SKIN = mat("skin", (226, 124, 92), ink=(112, 46, 42), smooth=True); BELLY = mat("belly", (250, 222, 170), on=SKIN, ink=(120, 72, 54), smooth=True)
FIN = mat("fin", (250, 206, 128), ink=(134, 80, 44), smooth=True); EYE = mat("eye", (44, 34, 40), rim=False)

def fish():
    body = M().join(lathe([(.001, .80), (.26, .62), (.42, .15), (.34, -.35), (.10, -.80)], 64, SKIN), T(rx=90))      # 绕 Z 旋成（半径，高度），再放倒，头朝 -Y
    body.skin = lambda P, cls, pid: (np.where(P[:, 2] < -.12 + .03 * np.sin(P[:, 1] * 9), BELLY, cls), pid)          # 按身上的位置分色，多大都是干净的边
    for x in (1, -1): body.join(sphere(.075, EYE, 1), T(x * .27, -.52, .12))
    back = M().join(plate([(-.30, 0), (.28, 0), (.10, .30), (-.22, .22)], .03, FIN), T(0, 0, .37, rz=90))
    p = Puppet("fish", {"root": (None, (0, 0, 0)), "tail": ("root", (0, .78, 0))}, [("body", "root", body), ("back", "root", back)], {},
               lambda q, pup: {"root": T(*q["at"], *q["turn"]), "tail": rot(0, 0, q.get("tail", 0))})
    u, v = np.meshgrid(np.linspace(0, .75, 8), np.linspace(-1, 1, 7), indexing="ij")                                  # 行沿着尾巴，列横着
    p.hangs = [dict(name="veil", joint="tail", P=np.stack([0 * u, u, v * (.06 + .45 * u)], -1), pin=1, stiff=.35, fall=.05, air=3, skin=lambda X: sheet(X, FIN, 0, FIN, th=.006))]
    p.rest = dict(at=(0, 0, 0), turn=(0, 0, 0)); return p
```

```python
# cuts.py
from scene import *
from cast import fish
TITLE, LANG, POSTER = "Fish", "en", ("a1", 24)

class Valley(Scene):                                                           # 一个地方 = 一张画，只量一次
    PIC, HORIZON = "valley", 505                                               # 画里的地平线在第几行：俯视多少由它算
    AT, M = (960, 540), 240                                                    # 世界的原点落在这个像素上，那里 1 米 = 240 像素
    CAST, FLY = fish, ("fish",)                                                # 谁在场。FLY 里的不踩地，没有影子和草

@cut("a1", 48)
class A1(Valley):
    """它游过山谷"""
    def play(s, st, f):                                                        # 第 f 帧，每个人是什么姿势
        t = f / 24; w = math.sin(t * 5)
        st.pose("fish", dict(at=(-1.6 + 1.5 * t, 0, .1 * w), turn=(0, 3 * w, 90 + 6 * w), tail=22 * math.sin(t * 5 - 1)))

@cut("a2", 48)
class A2(A1):
    """近看，傍晚"""
    LOOK, SUN, TINT = (960, 520, 1.8), LIGHT["dusk"], (1, .84, .78)
```

`./py film.py sheet fish` 看设计 → `./py check.py flow` 查动作 → `./py film.py still a1 24` 看一帧 → `./py run.py` 画全片。改完再跑一遍就补齐，只重画变了的；改了光、画和特效只重拍，不重画。

## 地方和镜头（`scene.py`）

先 `film.py grid 画名` 量出地平线和落脚点，写进地方；每一镜只写和它不同的。室内看不见地平线：把地板缝、桌沿往远处延长，交点那一行就是。

| 写 | 得到 |
| --- | --- |
| `LOOK = (x, y, 倍数)` | 看画的哪一块、放多大。人站在 (1, 2)，远近每一镜都站在同一丛草上，这样换镜头就不会跳位 |
| `PIC = "-valley"` | 画名前加个减号，就是同一张画左右翻过来：人头顶正好长出一棵树、一根电线杆，或同一个地方要换个样子时用 |
| `FACE = ("fox", 40, (960, 430), 4)` | 特写：放大 4 倍，第 40 帧它的头顶正好在画面这个位置。第一项也可以是世界里的一点 `(x, y, z)` |
| `SLOPE = 9.8` | 地面往右每走一步升高，单位度：人自己会踩着坡走，`gait(.., slope=s.SLOPE)`。左低右高为正 |
| `DOWN = 38` | 镜头往下看多少度，不写就由地平线算。俯视桌面、手里的东西用它，同时 `BLUR` 5 以上：画是平视的，虚了才不穿帮 |
| `GROUND = "grass"`，`"snow"`，`"floor"` | 脚前盖回草或雪；影子随光的方向和高低自动落 |
| `EDGE = ((0, 940), (700, 838), ..)` | 地面的上沿不是地平线时用：山坡、山脊、桥 |
| `LAYERS = "deer", "fox robin"` | 由远到近。写在同一串里的碰着彼此（抱、骑、递、戴、依偎，从门里、车里、洞里出来），**必须**画在一起；不写就按远近各画各的。门后要留够深的暗处，不然人先从墙里穿出来 |
| `SUN = (.6, .4, -.6)` | 光朝哪边走：往右、往远、往下。颜色自己从这张画里取，角色就不像贴上去的。阴、雨、雾、屋里没有太阳，写 `SUN = None`：没有投影，衣服有明暗，脸干净。也能用预设 `LIGHT["gold"]`。别的画风包一层：`hand("water", lit("画名", (.6, .4, -.6)))` 水彩，`"wash"` 水墨，`"flat"` 平涂海报 |
| `TINT = (.3, .38, .62)` | 画乘上颜色，白天那张就是它的傍晚或夜里 |
| `THEN = dict(SUN=.., TINT=..)` 加 `def then(s, f)` | 一镜之内变光：开灯、云过来、天黑、车灯扫过。返回 0 到 1，或 `slant((-1, .4), u)`，像窗帘一样从一侧扫过来。里面写 `LAYERS=("girl",)`，这盏灯就只照她 |
| `BLUR = 4`，`SOFT = {"deer": 5}` | 画、某一层虚焦。特写的背景虚 3–4 |
| `MOVE = [(0, (960, 540, 1)), (60, (1000, 520, 1.1))]` | 推拉摇。要摇得远，画宽一点，写 `WIDE = 2592` |
| `TRACK = [(0, (960, 540, 1.1)), (60, (960, 540, 1))]` | 写法一样，只动背后那张画：角色在原地走（`at` 不变），镜头像在跟着它。朝我们走就缩小，走远就放大，画虚一点 |
| `FLIP = True` | 整镜左右翻转：`flow` 说某人换了边，又不想重摆，就用它。画面里不能有字，光也会从另一边来 |
| `MIRROR = .2` | 地面映出站着的人：湿路 .2，打蜡的地板 .12，静水 .6 |
| `ON = 1` | 一拍一，给特别快的 |
| `def seen(s, name, f)` | 某一层什么时候在场 |
| `def under / between / over(s, a, f)`，`after` | 在所有人后面、某一层后面、最前面加烟、雨、灯；`after` 不跟着推拉摇动，片名、字幕写在这里：`over(a, 颜色, title("慢慢走"))`；歌词、旁白用 `caption(a, "一句话", 淡入淡出)`，雪地夜里都看得清，太长自己折行 |
| `s.px(x, y, z)`，`s.on(像素)` | 世界里的一点在画面哪里；画里地面上的像素在世界哪里：`at=s.on(1320, 760)` |
| `play` 里 `s.note("lamp", st.at("hand", 点, "girl"))`，`over` 里 `s.noted("lamp", f)` | 跟着手走的灯、跟着嘴走的白气 |
| `def set(s): st = super().set(); st.add("cart", cart()); return st` | 不会演戏的道具 |

套不进去的镜头就自己写 `cels(s, h)` 画角色、`shoot(s, f)` 拍一帧，照 `cuts.py` 样片；`Scene` 和手写的可以混在一部片子里。

## 方向和单位

- Z 向上；角色建模时脸朝 **-Y**，它的左手是 +X；相机从 -Y 往 +Y 看，y 越大越远。单位默认 1 = 1 米，巨物用 1 = 2 米并设 `Stage(unit=2)`。
- `turn=(0, 0, 90)` 向画面右走，这时镜头看到的是它的**右侧**（-X）。门、花纹、把手要做在朝镜头那一侧。
- 光的预设 `LIGHT`：dawn、ray、gold、noon、cloudy、dusk、night，样子见 `animals.jpg` 末尾。用 `dict(LIGHT["gold"], key=…)` 微调，全片一份。
- 转角色，不转相机：`LIGHT` 的太阳是按这台相机放在左上方的，转相机影子就和画对不上。
- 飞的、游的东西头要朝着去的方向。画反了自己很难发现，专门看一次。
- 离开的镜头给 3/4 背面：正后方看，什么角色都只剩一个圆盘。

## 用什么造

| 东西 | 工具 |
| --- | --- |
| 壶、灯、轮、塔、果子 | `lathe([(半径, 高度), ..], 64, 材质)` 一条轮廓线转一圈 |
| 管、绳、枝、螺旋 | `tube(一串点, 粗细, 材质)`，粗细可以每点一个数 |
| 门、翅、齿轮、招牌 | `plate([(x, z), ..], 厚, 材质)` 按轮廓切板，朝着 -Y |
| 箱、砖、车厢；柱；球 | `rbox(宽, 深, 高, 圆角, 材质)`；`cyl(半径, 高, 材质)`；`sphere(半径, 材质)`，中心都在原点，`m.join(它, T(x, y, z, rz=30))` 摆好 |
| 会弯会挤的身体 | `soft(ball, limb …)`，每张画重新熔成一体，关节像肉，不用蒙皮。放进 `live={名: f(W, pose) -> M}`：`W[关节]` 是世界矩阵，返回的网格、`skin` 和 `brush` 收到的点都是**世界坐标** |
| 布、旗、鳍、薄翼 | 点阵 + `Hang` + `sheet` |
| 杯里的水、瓶里的酒 | `fill(杯子的轮廓, 水面高, 颜色, 水面颜色)` |
| 招牌、书名、商标、球衣号码、手机屏 | `label(m, "小卖部" 或 "logo.png", at=.., wide=..)`，平的、卷在罐子上的、跟着身体走的都行，暗处自动变暗。用法在 `label.py` 开头 |
| 条纹、波点、格子、补丁、泥点；虎斑、三花、斑点 | `from label import dye`，`dye(cat(), "coat", 在哪里, 颜色..)`：图案长在毛、布和漆上，跟着身子走，也能随姿势里的一个数慢慢扩大。写法抄 `label.py` 里那几行，样子见 [`materials.jpg`](materials.jpg) 第二排 |
| 淋湿、踩水：毛、布 | `from label import wet`，`wet(cat(), "coat", 离水来的地方多远, far=.4, drop=.014)`，姿势里 `wet` 从 0 到 1。颜色是原色加深加浓，边上散着一颗颗雨点：少了它们，观众会当成影子或另一块布 |
| 一片会演戏的叶子、花瓣 | `plants.leaf("leaf", "maple")`，还有 plane oak beech willow petal ginkgo；落下来用 `st.pose(a, flutter(t, 从, 到, 秒数))`，两头悬停、中间滑落，准时落在“到” |
| 尾巴、须、触角 | 一串点 + `Hang` + `tube`；点阵写成姿势的函数，尾巴就能绕着身子睡 |
| 大片花纹 | `m.skin` 按位置分色 |
| 眼、嘴、字 | `m.brush` + `dab` / `pen`，按像素画，放多大都不锯齿 |

- **不会演戏的东西一行上镜头**：杯、信、球、伞、车，`prop("cup", 网格)`，几块拼的 `prop("jug", ("glass", a), ("lid", b))`；姿势写 `at`、`turn`、`size`，或一整个矩阵 `M`。有会转会弯的关节才要 `Puppet`。
- **`pid` 换号就多一条墨线**。接缝、面板、花瓣靠它；`smooth=True` 的材质折起来也不出线（皮肤、布）。`soft` 熔成一体的身子，胳膊贴着躯干也要有内侧那条线：让胳膊的 `pid` 从根部的 0 慢慢升到 .9，线就从那里长出来（`people.py` 的 `trunk`）。反过来，一块肉分成两个部件（手和小臂），两个网格写同样的 `flesh = "名"`，相接处就没有线。
- 描线用深一档的同色，不用黑：`ink=`。
- 自己带花纹的网格（写了 `skin` 或 `brush`）不能再 `join` 进别的，会报错：让它自己当一个部件。
- `kind`：`flat` 平涂，`enamel` 旧漆，会起斑生锈（新瓷器、新搪瓷用 `polish` 或 `flat`），`iron` 锈铁，`metal` 一道硬高光，`leaf` 三四种绿，`inside` 永远在暗里（嘴、管内），`glow` 自己发光，`polish` 擦亮的铜壶、釉、漆：几道硬边的亮带，`glass` 透明，看得见后面和里面的东西。样子见 [`materials.jpg`](materials.jpg) 第一排。
- `glow` 就是一块不受光的纯色，只有它会很呆。灯笼、灯泡要做亮、中、暗三种 `glow` 材质，在 `m.skin` 里按离火远近分三档：`np.select([b > .5, b > .02], [HOT, MID], EDGE)`。
- 旧痕迹由引擎沿接缝和朝天的面生成。自己撒随机斑点会变成迷彩。

## 角色怎么才好看

先看剪影：涂黑了还认得出才往下做。三个大形就够，一个地方复杂，其余干净。颜色三四种，主色要和背景大面积的颜色对着来（绿野配橙壳）。眼睛要有一大一小两个高光。大小靠零件说话：门、梯级、铆钉越小，它越大。设计在 `sheet` 里改，改一次几秒；进了镜头再改，一次几分钟。在片子的光里看：`film.py sheet 名 gold`；给角色写 `p.poses = [dict(..), ..]`，动起来的样子也会画出来：静止时好好的鲸尾，游起来可能像鱼尾。

## 动物（`animals.py`、`birds.py`，样子见 `animals.jpg`）

fox wolf cat dog bear rabbit deer fawn sheep，bluetail robin sparrow tit blackbird，现成可用；`./py film.py sheet deer gold -40` 画出它的每个姿势，最后的数是从哪个角度看。在 `cast.py` 里 `from animals import *`、`from birds import *`，再写 `def fox(): return beast("fox", **FOX)`、`def robin(): return bird("robin", **ROBIN)`，就能上镜头。要别的，拿最像的一种改数字，这就是耳廓狐：`beast("fennec", **dict(FOX, size=.3, coat=(236, 208, 164), socks=None, ears=("point", .15, .42, 30)))`。花色用 `dye`。

```python
# 在 play(s, st, f) 里，t = f / 24
p = gait(t, "trot", .42, heading=90, stop=1, to=(0, 0, 0))              # walk trot run：跑进来，第 1 秒起收步，前脚踩实，正好停在 to。.42 是体型
if t > 2.4: p = change(p, POSES["sit"], (t - 2.4) / .7)                 # stand sit lie sleep curl tuck graze stalk leap，howl 嚎 snarl 凶 cower 怕 bow 邀玩：脚一只一只迈过去，不会滑
p = add(p, head=(0, 0, -40 * ease((t - 4) / .3)), ears=.3)              # 在姿势上另外加戏
st.pose("fox", p); L = st.at(*st.cast["fox"].crown, "fox")              # 头顶此刻在哪；叼东西 .mouth，驮东西 .back，挂在鹿角上 .crook
st.pose("robin", dict(at=tuple(L), turn=(0, 0, -82), **perk(f)))        # 停着的鸟；飞用 wings(f)，蹦用 hop(f, 起跳帧, 从, 到)
```

- 姿势是字典，能加戏的有：`neck` `head` `mid` `chest` `hips` `tail`＝（低头，歪，转向自己左边；`tail` 相反，正数往右），单位度；`z` 身子高低；`ears` 0 竖 1 贴；`jaw` 张嘴，.3 吠，1 打哈欠；`bend` 身子弯；`wrap` 尾巴绕身，1 绕左 -1 绕右；`wag` 摆尾。左右反了用 `mirror`。
- **脸会演戏**：`eyes` 0 闭 1 睁，`brow` -1 愁 1 怒，`wide` 惊，`look=(向自己左边, 向上)` 只转眼珠，`tear` 含泪，`glad=1` 加闭眼是笑。特写靠它们，远景看不见，用耳朵和身子。
- `change(a, b, u)` 里 b 写了 `at`、`turn`，它就边换姿势边走过去；要留在原地就别带。
- 穿衣服、戴帽子：另做一个 `live` 部件挂在同一个 Puppet 上，`p.K` 里是它身上的尺寸（胸围、头的大小、眼睛的位置），`bib=0` 收起胸前的毛。
- 睡着：`sleep` 下巴搁在爪上，都能用；`curl` 团成一圈，给狗、猫、狐狸、熊；`tuck` 头搁在肋上，给鹿和羊。呼吸：`add(p, z=.012 * breath(t))`，别的都不动。
- 步子的快慢由体型算好了，嫌慢就换 `trot`、`run`，别给 `walk` 加速；要踩着音乐走写 `beat=一拍几秒`，人也一样。兔子用 `hop`，不会像狗那样走。
- 跳：站着起跳用 `jump(t, 从, 到, 体型)`，跳远、扑、上墙都行，下蹲、腾空、落地缓冲都带着；`jump(None, 从, 到, 体型)` 给出蹬地、离地、着地的秒数，配音对着它放。跑着跃过去用 `gait(t, "run", .., leap=(第几秒, 多高))`。
- 戏的顺序：耳朵 → 头 → 身子，各差 2–4 帧。吃惊是先定住 6 帧，不是先跳。
- 小鸟飞一拍一，扇一阵、收翅滑一阵。落地：身子立起来，尾巴张开，脚先到，被踩的东西沉一下。

## 人

先别画。为什么、换成什么、用户坚持要时怎么办，都在 [`people.md`](people.md)。

## 会摆的东西（`Hang`，试出来的数）

| | stiff | air | fall | 说明 |
| --- | --- | --- | --- | --- |
| 晾的布、旗 | .10 | 4.5 | 1 | 风要横穿绳子的方向，顺着吹只会叠成一条 |
| 触角、天线 | .55 | 1.4 | .12 | 自己会抖 |
| 鱼尾、纱 | .35 | 3 | .05 | |

`h = st.hanging("sheet")` 之后：`h.wind = (..)` 给它自己的风，一只袖子就会自己招手；`h.cut = True` 飞走；`h.short = .3` 缩进去；改 `h.X` 改静止形状。

## 动得像活的

- 角色一拍二，远的慢的一拍三，飞快的一拍一；相机永远一拍一。物理每帧都算。
- 两个姿势之间必须有快慢：`ease`，大重量用 `"heave"`，弹一下用 `"over"`。到位以后停住，至少 6 帧。
- 晚到：头比身子晚，尾比头晚（正弦里减相位，或 `motion.at(..., lag=)`）。
- 眨眼、张嘴、看向哪里：`path([(帧, 值), ..], f)` 平滑走过关键帧，不会冲过头；`snap` 直接跳过去，第三个数是用几帧跳到：转头小动物 5，大的 10，一格就转过去像断了脖子。
- 循环的动作（游、飞、走）先挑最后一帧的姿势，再倒推相位：定格的那张要最好看。
- 道具换手、抛接、被风吹走：道具自己是一个 `prop`，位置用 `M=rig.between(A, B, u, high=.6, spin=(0, 0, 360))`，从一个挂点到另一个，能带弧线和旋转（灯笼见 `lantern-whale` 的 `C03`）。换手只用四五帧，交完给绳子一阵短风，自然有余摆。落到头上、桌上的，先到正上方再落下，斜着来会穿过去。
- 被打中、摔倒、甩飞：先定住 2–3 帧让人看清碰到了，再飞；落地弹一下，滚半圈，起来慢。
- 全身同时停就死了。停的时候留一样东西在动：布、须、草、烟。
- 抖动分开写：角度用度，位置用米。两段骨头的手臂会把 2 厘米放大成 20 度的甩动。

## 自己写 `shoot` 时怎么叠

背景 `view(bg(..))` → 远处的烟 → `stand(画, *cel(..), xs, ys)` 把角色种进草地 → 近景虚化的草 → 光晕 `screen` → `bloom`。

- `stand` 一次做三件事：影子沿着坡压暗地面，放角色，再把画里的草（连同影子）盖回脚前。`xs, ys` 是画里地面的上沿；站在草地中间就给 `foot=`；加 `t=f / 24`，脚前的草就随风弯。
- 让相机迁就画：`st.aim((900, 905), 620)`，原点落在画的第 900 列、905 行，那里 1 米长 620 像素。
- 跟拍：在天上靠 `recipes.flight` 的碎雾掠过镜头，在地上跑用 `recipes.alongside`；别用虚焦的树枝。角色横穿一张宽画用 `lay(画, *cel(..), dx, dy)`。
- 推拉摇放在 `shoot` 里做，角色和背景用同一个 `view`；想要纵深就让背景走得慢一点。镜头在动时，画角色用更大的画布 `Stage(res=(2400, 1350))`。
- `cels()` 里算出的位置（烟囱口、手、脚）用 `h.keep(名, 列表)` 存，`shoot` 里 `kept(镜, 名)` 取。
- 颗粒不要烤进画面，播放器里实时加：省一成码率。

## 出错对照

| 现象 | 原因 |
| --- | --- |
| 角色浮着 | 没有接触影，或地面线是目测的；在坡上是没写 `SLOPE` |
| 换了镜头，人换了位置 | 两镜各量各的。写成同一个地方，只改 `LOOK` |
| 草尖发蓝，或脚前一排草像梳子 | 直接用原画盖草，改用 `Scene` 或 `stand()` |
| 两个人挨着，中间有缝或互相压住 | 写在 `LAYERS` 的同一串里 |
| 看着还是 3D | 高光或影子是渐变，或者一拍一了；影子边界太碎就加大 `scene["soft"]` |
| 伞柄、栏杆的影子落在衣服上像印花、像污渍 | 让那个部件不投影：`p.noshade = ("shaft",)` |
| 大特写里影子成了怪形状 | 只给这一镜换光的方向 `SUN = dict(LIGHT["noon"], sun=(..))`；只嫌脸上脏，`term={"": .12, "skin": -.5}`，脸就不分明暗 |
| 线太密太黑 | `scene["weight"]=.8`；面板太多就合并 `pid` |
| 东西穿进喇叭口、壶嘴 | 里面那层换 `inside` 材质，背板往里挪 |
| 太阳方向不对 | 你转了相机 |
| 远景里的叶子像雪花 | `leafrnd` 调低，`leafrim=False` |
| 画面突然跳 | 模拟里用了没有固定种子的随机数，或两个进程算出不同的动作 |
