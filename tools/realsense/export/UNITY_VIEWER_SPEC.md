# Degraf Unity 报警点云回放 v1

你是 Unity C# 实现者。按本文做一个独立 Unity 工程里的 **Degraf 模块**。不要扩大范围，不要接入 RealSense 实时流、CUDA、场景流重算、KITTI 内部格式或 PuzzleBot 轨迹。

## 做什么

播放一段已经算好的工业视觉结果：**绿色传送带**上有钥匙扣经过，每一帧是一张彩色点云，HUD 显示 `IDLE` / `MOVING`，运动区域在点云里被暖色标出，并显示 MAIN 报警框信息。这一版要证明的是：

- 深度点云能在三维里看懂传送带场景（不是早期手推盒子的桌面序列）
- 报警状态会随帧在 `IDLE` 与 `MOVING` 之间切换（本样例 **46** 帧，**Degraf/InterpoNet** 光流；`MOVING=15`，`IDLE=31`）。导出侧用 `release_frames=2` 保持短缺口，避免钥匙扣还在皮带上时 HUD 闪回 IDLE。
- 不是在 Unity 里重跑光流或场景流

这是成果回放，不是物理仿真，也不是数字孪生。

**默认关闭场景流叠加。** 用键盘 `V` 和屏幕按钮开关：打开后显示本帧位移箭头 + |SF| 着色。不要默认一直开。不做实时直播、不与 PuzzleBot 同屏。

## 工程

- 工程在独立仓库 `vision-unity-showcase`，不要放进 `DegrafFlowGPU`。
- Unity 2022.3 LTS 或 Unity 6。Built-in Render Pipeline。不使用付费插件。
- 场景名 `DegrafAlarmCloud`，放在 `Assets/Degraf/Scenes/`。
- 脚本放在 `Assets/Degraf/Scripts/`。
- 点云着色、坐标换算、回放时间轴、简单 HUD 若两边都会用，可放 `Assets/Shared/`；本场景专用逻辑留在 `Assets/Degraf/`。
- 把整个样例包拷到：

`Assets/StreamingAssets/Degraf/seq_belt_keychain_alarm/`

运行时用 `Application.streamingAssetsPath` 拼接相对路径读取，**不要写死本机绝对路径**。

若工程里还留着旧的 `seq_box_slide_002_alarm`，删掉或不要再指向它——那是早期手推盒子数据，不是这一版要演示的传送带。

源文件在 Degraf 仓库：

`tools/realsense/export/samples/seq_belt_keychain_alarm/`

至少需要其中的：

- `frames.csv`
- `clouds/0001.ply` … `clouds/0046.ply`
- （建议一并拷）`checkpoints.csv`、`meta.txt`

格式以该包为准。字段说明见同目录 `PROTOCOL.md`。

## 输入格式

### frames.csv

第一行是表头。之后每行一对帧，逗号分隔，16 列：

`id,stamp,src_frame0,src_frame1,status,n_blobs,raw_pct,clean_pct,blob_x,blob_y,blob_w,blob_h,blob_area,blob_sf_mm,n_points,ply`

| 字段 | 含义 |
| --- | --- |
| id | 包内序号，从 1 开始 |
| stamp | 回放时钟上的秒（Degraf 导出按 pair 序号 0…45）；不是 Unix 时间 |
| src_frame0 / src_frame1 | 这一对的两帧：KITTI `image_2/{n}_10.png` 与 `{n}_11.png` 的序号，后者等于下一对的 `_10`。同一行两列必须不同 |
| status | `IDLE` 或 `MOVING` |
| blob_* | MAIN 框在 frame0 图像上的像素框；IDLE 时为 0 |
| blob_sf_mm | MAIN 内平均场景流幅度，毫米 |
| n_points | 对应 ply 顶点数 |
| ply | 相对包根目录的路径，如 `clouds/0001.ply` |

本样例必须有 **46** 行数据（不含表头），id 为 1…46，且每个 `ply` 文件存在。按 `id` / 文件顺序播放；`stamp` 递增。其中 **31** 帧 `IDLE`、**15** 帧 `MOVING`。第一段连续运动约 id 11–21，第二段约 id 39–42。

### clouds/*.ply（v2）

Header 含 `comment degraf_alarm_cloud_v2`，属性顺序固定：

`float x y z`，`uchar red green blue`，`float sf_x sf_y sf_z`

- 位置与场景流单位都是 **米**
- 坐标系：RealSense 对齐彩色相机，**x 右、y 下、z 前**
- RGB：彩色图 + 运动暖色（开关关闭时用这个）
- `sf_*`：该点从 frame0 到 frame1 的场景流 \(P_1-P_0\)，相机系。**不是**物体多帧轨迹，只是这一对帧的瞬时位移。本样例物体在画面中向左（u 减小），因此 `sf_x` 为负（约 −28…−40 mm）

解析：读完 `end_header\n` 后 **27 字节/点**，无 padding：12 + 3 + 12。若仍按 15 字节读会错位。`n_points` 必须与 `element vertex` 一致。本样例约 19–20 万点/帧，binary 段约 5.3 MB。

## 坐标系

文件里的坐标不是 Unity 坐标。源坐标系是相机：x 向右，y 向下，z 向前。本样例点云大致在相机前方几十厘米到约 1.5 米。不要把文件里的 y 当成向上。

读入每个点后立刻换成 Unity（x 右、y 上、z 前）：

```
ux = x
uy = -y
uz = z
usx = sf_x
usy = -sf_y
usz = sf_z
```

场景流三个自检来自 `clouds/0011.ply`（id=11，MOVING）。只验符号与公式，误差小于 **1e-4** 米：

| tag | 相机 sf (x, y, z) m | Unity sf (x, y, z) m | \|SF\| |
| --- | --- | --- | --- |
| SF-A | (-0.029970, -0.001778, 0.000000) | (-0.029970, 0.001778, 0.000000) | 30.0 mm |
| SF-B | (-0.037822, -0.003581, 0.001003) | (-0.037822, 0.003581, 0.001003) | 38.0 mm |
| SF-C | (-0.020990, -0.001770, 0.000000) | (-0.020990, 0.001770, 0.000000) | 21.1 mm |

用 `checkpoints.csv`（或 `meta.txt` 里的 check 行）做自检。这些是第一帧深度图上三个有效像素的相机坐标，**不是**要求你在点云里精确搜到同一点；只验证换算公式。误差小于 **1e-4** 米：

| tag | 相机 (x, y, z) m | Unity (x, y, z) m |
| --- | --- | --- |
| A | (-0.048442, 0.052807, 0.302998) | (-0.048442, -0.052807, 0.302998) |
| B | (0.043354, 0.058993, 0.301003) | (0.043354, -0.058993, 0.301003) |
| C | (-0.104064, -0.020119, 0.312001) | (-0.104064, 0.020119, 0.312001) |

换算后应能看见**传送带平面**（深度约 0.22–0.33 m 一带有密集点）与物体；不要把整云压到 `y = 0`。本包约 19–20 万点/帧，网格抽样，颜色经导出伽马提亮；MOVING 帧 MAIN 区应有明显暖色点。

## 场景内容

1. 点云：当前帧一个 `Mesh`（`MeshTopology.Points`，`IndexFormat.UInt32`），顶点颜色来自 ply。上一帧点云替换即可，不必保留历史拖影。
2. 状态色：HUD 大字 `MOVING` 用醒目暖色（如橙红），`IDLE` 用绿色。点云本身已有运动暖色，不要再全局改色。
3. MAIN 框：当 `n_blobs >= 1` 时，HUD 显示  
   `MAIN box x,y,w,h area=… mean|SF|=…mm`。  
   可选：在点云附近用一个半透明线框示意（不要求精确投影到每个像素）。
4. 参考：可放一个不参与碰撞的浅色地平面，仅帮助看方向；点云高度仍跟随数据。
5. 灯光：一盏方向光，保证点云顶点色能看清。
6. 相机：默认放在能看见整条传送带区域的斜前方，再提供一个更近的特写机位。
7. **场景流开关（默认关）**  
   - HUD 按钮「Scene flow」+ 键盘 `V` 切换。  
   - **关**：现在这样，RGB 点云 + 暖色报警区。  
   - **开**：  
     1. 点云按 \|SF\| 着色（0→暗，满量程 40 mm→亮暖色；无效/接近 0 保持暗）。  
     2. 对 \|SF\| ≥ 20 mm 的点抽稀画箭头（建议再隔 8 个点画 1 个，不要 20 万根）。箭头从点位置指向 `position + sf_unity * 8`（8 为放大倍数，让 30 mm 位移在场景里约 24 cm 可见）。箭头用 LineRenderer 或 Debug 线即可，青色或黄，与暖色点区分。  
     3. HUD 显示 `Scene flow ON` 和满量程 `40 mm`。  
   - 不要把箭头连成跨帧轨迹线。每一帧只表示这一对的位移方向。

## 播放

- 按相邻两行的 `stamp` 推进。在两个样本之间保持当前点云，到下一 `stamp` 再切换（阶跃即可；点云不做几何插值）。
- 播放时间 0 对应第一行 stamp，结束对应最后一行 stamp。本样例跨度约 **45** 秒；默认倍速可用 **2** 或 **4** 缩短演示。
- 默认倍速 **1**；提供 0.5、1、2、4 四档（点云切换比轨迹车慢，不要默认 10x）。
- 播到末尾停在最后一帧，不要循环，除非按重头开始。
- `Space`：播放 / 暂停。
- `R`：回到 id=1 并暂停。
- `C`：在「总览相机」和「特写相机」之间切换。
- `V`：场景流叠加 开/关（默认关）。屏幕上也要有按钮。
- 数字键或 UI 切换倍速。键盘和屏幕按钮都要有，屏幕按钮是必须的。

## 界面

用 uGUI 做一个简单 HUD，运行后就能看见：

- 播放 / 暂停、重头开始
- 倍速
- 当前 `id`、`stamp`（秒）、`status`
- `blob_sf_mm` 与 `n_points`
- 固定文字：`46 pairs, seq_belt_keychain`
- 固定文字：`Alarm cloud replay (Degraf/InterpoNet + motion_alarm)`
- 固定文字：`Not live RealSense`
- 当前相机名称：Overview 或 Closeup

文件打不开、`frames.csv` 列数不对、不足 46 行、缺某个 `ply`、ply 顶点数与 `n_points` / header 不一致、或 `status` 不是 `IDLE`/`MOVING` 时，**不要静默失败**。HUD 上显示具体错误（例如 `missing clouds/0003.ply`）。

## 脚本划分

只要这些职责，可以合并成更少的文件，但不要再拆出一套框架：

- 解析 `frames.csv`，加载当前 ply，做坐标换算和三个检查点
- 把点云写入 Mesh
- 按 stamp 驱动帧切换
- 两个相机切换
- HUD 和键盘

进入 Play 后自动开始播放，不需要再点场景里的物体。

## 不要做

- 不读 `/tmp/degraf_live`，不做实时网络或 RealSense 插件
- 不读 KITTI `training/`、`flow_noc`、disparity PNG、Degraf/TRT 中间结果
- 不在 Unity 里重算光流、场景流、报警
- 不接 PuzzleBot 的 `poses.txt`，不画轨迹小车
- 不做轮速、IMU、占用栅格
- 不把 Degraf 与 PuzzleBot 合成一个万能 Viewer（两个 Scene 分开）
- 不在 Unity 里自己估场景流；只读 ply 里的 `sf_x,sf_y,sf_z`
- 不以样例包为准之外再发明列；`frames.csv` 仍是 16 列
- 不要继续使用已废弃的 `seq_box_slide_002_alarm` 手推盒子样例

## 完成标准

Play 之后自动开始：能看见**传送带**点云（不是人手推盒子），HUD 先出现 `IDLE`，随后切到 `MOVING`，帧随时间切换，运动区域呈暖色。`Space`、`R`、`C` 和倍速按钮都有效。控制台或 HUD 能确认检查点 A/B/C 的换算值通过自检（误差 &lt; 1e-4）。缺文件时 HUD 有明确错误而不是空白场景。
