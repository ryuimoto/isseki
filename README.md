# 石カウンター (isseki)

庭石・装飾の石が写った画像をブラウザにアップロードすると、写っている石の個数と検出位置をアノテーションした画像を返すローカル Web ツール。

## 仕組み

- バックエンド: FastAPI + FastSAM (Ultralytics, `FastSAM-x` モデル) で everything-mode のセグメンテーション
- **プロトタイプ参照型フィルタ**: 最高 confidence の検出をその画像の「お手本の石」として扱い、他の候補は面積・色・テクスチャがお手本に近いもののみ採用 (絶対閾値だけでは石と背景の暗い茂みなどを区別しきれないため、画像毎に基準が自動調整される)
- フロントエンド: 単一の HTML ページ。画像をアップロードして結果を表示するだけ
- 推論はすべてローカル CPU で実行 (有料 API 不使用)。Mac M1 で 1 枚あたり数秒

## セットアップ

前提: [uv](https://docs.astral.sh/uv/) がインストールされていること。

```bash
uv sync
```

## 起動

```bash
uv run uvicorn main:app --reload
```

初回起動時に FastSAM のモデル重み (`FastSAM-x.pt`, 約 138 MB) が自動でダウンロードされます。

ブラウザで http://127.0.0.1:8000 を開き、画像を選んで「数える」を押すと数秒で結果が表示されます。

## チューニング

`stone_counter.py` の冒頭にある定数を画像に合わせて調整できます。

### 段階1: 粗フィルタ (明らかにノイズな候補を捨てる)

| 定数 | 役割 | 既定値 |
| --- | --- | --- |
| `COARSE_MIN_AREA_RATIO` | 画像面積に対する最小マスク面積 | 0.005 |
| `COARSE_MAX_AREA_RATIO` | 同最大マスク面積 (背景全体マスクを除外) | 0.30 |
| `COARSE_MIN_BBOX_FILL` | 外接矩形に対する充填率の下限。細長すぎる形を除外 | 0.3 |
| `COARSE_MAX_MEAN_BRIGHTNESS` | 平均輝度の上限 (0–255)。明るすぎる領域 (砂利など) を除外 | 180 |
| `COARSE_MAX_MEAN_SATURATION` | 平均彩度の上限 (0–255)。緩めに設定 (段階2で再評価) | 120 |

### 段階2: プロトタイプ参照型フィルタ

| 定数 | 役割 | 既定値 |
| --- | --- | --- |
| `PROTO_MIN_CONF` | 最高 confidence の候補がこの値未満なら「石なし」とする (誤検出の防止策) | 0.40 |
| `PROTO_AREA_MIN` | お手本の面積に対する許容下限の倍率 | 0.35 |
| `PROTO_AREA_MAX` | お手本の面積に対する許容上限の倍率 | 2.5 |
| `PROTO_BRIGHTNESS_DELTA` | \|お手本の mean_L との差\| の許容上限 | 50 |
| `PROTO_SATURATION_DELTA` | \|お手本の mean_S との差\| の許容上限 | 20 |
| `PROTO_STD_DELTA` | \|お手本の mask内輝度標準偏差との差\| の許容上限。テクスチャ違いで誤検出を除外 | 20 |

### FastSAM パラメタ

| 定数 | 役割 | 既定値 |
| --- | --- | --- |
| `FASTSAM_CONF` | 推論時の confidence しきい値。低くすると候補が増える | 0.30 |
| `FASTSAM_IOU` | 推論時の NMS IoU。低くすると近接マスクが抑制される | 0.7 |
| `DEDUP_IOU` | 採用後の重複除去 IoU しきい値 (積み石の段層を1つにまとめやすく低め) | 0.4 |

### 調整の指針

- **大きさがバラバラな石** (例: 親石+小石が混在): `PROTO_AREA_MIN` を下げる / `PROTO_AREA_MAX` を上げる
- **色がバラバラな石**: `PROTO_BRIGHTNESS_DELTA` / `PROTO_SATURATION_DELTA` を上げる
- **赤・青・緑などの有彩色の装飾石**: `COARSE_MAX_MEAN_SATURATION` と `PROTO_SATURATION_DELTA` を上げる
- **何も写っていない画像でも 1 個と返してしまう場合**: `PROTO_MIN_CONF` を上げる (0.5〜0.6 程度)
- **写るべき石が見落とされる場合**: `FASTSAM_CONF` を下げる (0.2 など)

### 既知の限界

- 数十個以上の小石が密集した画像は未対応 (1〜20個の想定)
- 背景にメインの石とほぼ同サイズ・同色の物体がある場合、プロトタイプ比較でも区別できず誤検出することがある
- お手本となる最高 confidence の検出が誤検出 (例: 大きな茂み) だった場合、本物の石が排除される可能性がある — `PROTO_MIN_CONF` を上げると緩和

## ファイル構成

```
.
├── main.py             # FastAPI アプリ
├── stone_counter.py    # FastSAM 推論 + フィルタ + 描画
├── templates/
│   └── index.html      # アップロード UI
├── pyproject.toml
└── README.md
```
# isseki
