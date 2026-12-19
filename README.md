# ljack

`async` / `async-http` 製のローカル SSE リバースプロキシと、Pure Ruby で記述した ONNX Seq2Seq 自己回帰推論ループを組み合わせた gem です（Ruby 3.2+ 対応）。

Claude Code の `ANTHROPIC_BASE_URL` を差し替えて、ストリーミング出力中の日本語テキストだけをリアルタイムに書き換えます（`tool_use`・`thinking`・CommonMark コードブロック・インラインコード・URL は保護）。

## アーキテクチャ

```text
Claude Code (ANTHROPIC_BASE_URL=http://127.0.0.1:8787)
  │
  ▼
[Async::HTTP::Server / Client (Non-blocking Fibers)]
  ├─ 非SSEリクエスト・tool_use・thinking・コードフェンス（```/~~~/インデント/4連+）は素通し
  └─ SSE text_delta を文単位（。！？\n）でバッファリング
       │
       ▼
  [Ljack::Pipeline]
    ├─ Stage 1: Markdown 接頭辞分離・インラインコード/URL マスキング・ルール変換
    ├─ Stage 2: Ljack::Onnx::InferenceWorker + Ljack::Onnx::Seq2Seq（任意・遅延ロード）
    │    • OrtApi::Run を FFI blocking: true でラップして GVL を解放し、
    │      Thread::Queue 経由で Async イベントループを止めずに ONNX 推論を実行
    │    • encoder_hidden_states / past_key_values は OrtValue のままゼロコピー再利用
    │    • stateless / split KV-cache / merged KV-cache (use_cache_branch) の 3 形式に対応
    └─ Stage 3: 出力整合性ガード（プレースホルダ・英字技術語・数値・否定極性）＋復元
```

## 別 PC でのインストールと起動（Python 不要 / Ruby 3.2+ のみ）

GitHub Releases に `ljack-t5-small-onnx.tar.gz`（および `.sha256` / `.gem`）が置いてあるため、別 PC では Ruby だけで完結します。

```bash
# 1. gem をインストール（clone して install する場合）
git clone https://github.com/kyuuri1791/ljack.git
cd ljack
bundle install
bundle exec rake install

# （または Releases の .gem を使う場合）
# curl -LO https://github.com/kyuuri1791/ljack/releases/latest/download/ljack-0.2.0.gem
# gem install ./ljack-0.2.0.gem

# 2. 学習済み ONNX モデルを SHA-256 検証付きで ~/.cache/ljack/models/ljack-t5-small-onnx へ自動取得
ljack download-model --github kyuuri1791/ljack

# 3. プロキシ起動（キャッシュ済みモデルを自動検出するため --model 指定不要）
ljack serve --log-rewrites
```

別ターミナルで Claude Code を起動します：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

ONNX を使わずルールベースのみで動かしたい場合は `--no-onnx` を付けます（`OnnxRuntime` / `Tokenizers` をロードせず起動します）：

```bash
ljack serve --no-onnx --log-rewrites
```

## すぐ試す（検証用 ONNX デモモデル）

外部モデルをダウンロードしなくても、Pure Ruby で標準 opset 13 の小さな Encoder / Decoder ONNX モデルを生成して `OnnxRuntime` + Pure Ruby 推論ループ全体を試せます。

```bash
cd ~/ljack

# 1. テスト実行（SSE リライタ、Pipeline ガード、ONNX Seq2Seq、ModelStore、モック E2E）
bundle exec rake test

# 2. 検証用の超軽量 ONNX Encoder/Decoder モデルを生成
bundle exec exe/ljack demo-model ./tmp/demo_onnx_model

# 3. ONNX モデルの入出力テンソル名・KVキャッシュ形式を確認
bundle exec exe/ljack inspect-model ./tmp/demo_onnx_model

# 4. ルール変換を切って Pure Ruby ONNX Seq2Seq ループ単体で変換を試す
bundle exec exe/ljack transform \
  --model ./tmp/demo_onnx_model \
  --no-rules \
  "重要な点として、この機能を使用することができます。"
```

## 実モデル（専用ファインチューニング & Hugging Face T5）

### 1. 専用日本語 T5 モデルを学習して ONNX 化する

`retrieva-jp/t5-small-long`（77M）をベースに、技術日本語・Markdown 構造・専門用語を維持しつつ Claude 特有の翻訳調を直す専用モデルを CPU（AVX-512 BF16）で学習・量子化 ONNX 化できます。

```bash
# データセット生成（翻訳調リライト + 無改変維持ペア）
.venv/bin/python scripts/build_dataset.py

# CPU ファインチューニング（約6分）
.venv/bin/python scripts/train_naturalizer.py \
  --base-model retrieva-jp/t5-small-long \
  --output ./models/ljack-t5-small-pt \
  --epochs 4

# KV-cache 対応 ONNX エクスポート + INT8 量子化
.venv/bin/python scripts/export_t5_onnx.py \
  --model ./models/ljack-t5-small-pt \
  --output ./models/ljack-t5-small-onnx \
  --quantize

# プロキシ起動
bundle exec exe/ljack serve \
  --model ./models/ljack-t5-small-onnx \
  --onnx-threads 4 \
  --log-rewrites
```

### 2. 任意の Hugging Face T5 モデルを ONNX 化する

```bash
.venv/bin/python scripts/export_t5_onnx.py \
  --model KTaskn/t5-base-japanese-snow-extended \
  --output ./models/t5-ja-onnx \
  --quantize

bundle exec exe/ljack inspect-model ./models/t5-ja-onnx
```

## 主なファイル構成

- `lib/ljack/proxy/server.rb` — `Async::HTTP::Server` / `Client` によるストリーミング SSE リバースプロキシ
- `lib/ljack/sse/parser.rb`, `lib/ljack/sse/stream_rewriter.rb` — SSE パーサ・文単位バッファ・CommonMark コードフェンス/`tool_use` バイパス状態機械
- `lib/ljack/pipeline.rb` — マスキング・ルール変換・ONNX 推論・出力整合性ガードの統合パイプライン
- `lib/ljack/onnx/seq2seq.rb` — Pure Ruby ONNX Seq2Seq 推論ループ（`OrtApi::Run` GVL 解放・`OrtValue` KV-cache 再利用）
- `lib/ljack/onnx/inference_worker.rb` — `Thread::Queue` によるノンブロッキング推論ワーカー
- `lib/ljack/onnx/demo_model_builder.rb` — Pure Ruby ONNX Protobuf 生成器（検証用デモモデル）
- `lib/ljack/model_store.rb` — GitHub Releases / URL からの SHA-256 検証付きモデル自動取得・キャッシュ管理
- `lib/ljack/text/masker.rb`, `lib/ljack/text/rule_naturalizer.rb` — インラインコード/URL マスキング＆日本語翻訳調ルール変換
- `scripts/build_dataset.py`, `scripts/train_naturalizer.py`, `scripts/export_t5_onnx.py` — 学習・ONNX 化スクリプト
