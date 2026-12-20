# ljack

ローカル LLM（`llama-server`）を使って、追加の API コストなしで Claude Code の日本語出力（英語直訳調・翻訳調）をリアルタイムに自然な技術日本語へ補正するローカルプロキシ gem です。

## 動作環境（ターゲット）

- Ruby 3.2 以上（依存 gem は `async` / `async-http` のみ）
- **macOS**: Apple Silicon Mac（MacBook Air M2 以降、Metal GPU 自動活用）
- **Linux / WSL2**: NVIDIA GPU（CUDA 12.x 以降、VRAM 8GB 以上推奨）

## クイックスタート

### macOS（MacBook Air M2 以降）

```bash
# 1. llama.cpp をインストール（初回のみ・Apple Silicon Metal 対応）
brew install llama.cpp

# 2. ljack を取得して起動（初回起動時にモデルを自動ダウンロード）
git clone https://github.com/kyuuri1791/ljack.git
cd ljack
bundle install
bundle exec exe/ljack serve --log-rewrites
```

### Linux / WSL2（NVIDIA GPU）

```bash
git clone https://github.com/kyuuri1791/ljack.git
cd ljack
bundle install

# 公式 CUDA 版 llama-server を ~/.cache/ljack/llama-server/ に自動導入（初回のみ）
bundle exec exe/ljack setup

# 起動（初回起動時にモデルを自動ダウンロード）
bundle exec exe/ljack serve --log-rewrites
```

### Claude Code を接続する

別ターミナルで `ANTHROPIC_BASE_URL` を指定して Claude Code を起動します：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

## モデル自動選択とプリセット

`--model` を省略すると（デフォルト: `auto`）、環境に応じて自動でモデルを選択します。

| プリセット | モデル (`Q4_K_M`) | サイズ | 自動選択される環境 |
|---|---|---:|---|
| `4b` | `unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M` | ~2.3 GB | macOS メモリ 16GB 以下（M2/M3/M4 Air 等） / VRAM 8GB 未満 |
| `8b` | `unsloth/Qwen3-8B-GGUF:Q4_K_M` (`no_think`) | ~4.7 GB | NVIDIA GPU VRAM 8GB 以上 / macOS メモリ 24GB 以上 |

手動で切り替える例：

```bash
# 速度優先（4B）
bundle exec exe/ljack serve --model 4b --log-rewrites

# 品質優先（8B）
bundle exec exe/ljack serve --model 8b --log-rewrites

# 任意のローカル GGUF / Hugging Face リポジトリを指定
bundle exec exe/ljack serve --model /path/to/model.gguf
bundle exec exe/ljack serve --model bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M
```

## 外部のローカル LLM サーバー（llama-server / Ollama 等）を使う

既に起動している OpenAI 互換 API（`/v1/chat/completions`）に繋ぐ場合は `--llm-url` を指定します（この場合 `ljack` は `llama-server` を自動起動しません）：

```bash
bundle exec exe/ljack serve --llm-url http://127.0.0.1:8080/v1 --log-rewrites

# Ollama の例
bundle exec exe/ljack serve --llm-url http://127.0.0.1:11434/v1 --model qwen3:8b --log-rewrites
```

## アーキテクチャ

```text
Claude Code (ANTHROPIC_BASE_URL=http://127.0.0.1:8787)
  │
  ▼
[Async::HTTP::Server / Client (Non-blocking Fibers)]
  ├─ 非SSEリクエスト・tool_use・thinking・コードフェンス（```/~~~/インデント/4連+）・テーブル行は素通し
  └─ SSE text_delta を文単位（。！？\n）でバッファリング
       │
       ▼
  [Ljack::Pipeline]
    ├─ Stage 1: Markdown 接頭辞分離（見出し・テーブル・水平線スキップ）・インラインコード/URL マスキング
    ├─ Stage 2: Ljack::Llm::Client → ローカル llama-server (Metal / CUDA)
    │    • システムプロンプト KV キャッシュ再利用 (`cache_prompt: true`)
    │    • 無損失 n-gram 推測デコード (`--spec-type ngram-simple`)
    │    • タイムアウト・通信エラー時は原文フォールバック（ストリームを止めない）
    └─ Stage 3: 出力整合性ガード（プレースホルダ・英字技術語/数値の多重集合一致・文末否定・依頼/疑問・括弧/Markdown記号・反復検知）＋復元
```

## テスト・動作確認

```bash
cd ~/ljack
bundle exec rake test
```

単文の変換確認：

```bash
bundle exec exe/ljack transform "文字の大きさを32pxに設定することができます。"
```

## 主なファイル構成

- `lib/ljack/proxy/server.rb` — `Async::HTTP::Server` / `Client` によるストリーミング SSE リバースプロキシ
- `lib/ljack/sse/parser.rb`, `lib/ljack/sse/stream_rewriter.rb` — SSE パーサ・文単位バッファ・CommonMark コードフェンス/`tool_use` バイパス状態機械
- `lib/ljack/pipeline.rb` — マスキング・ローカル LLM 呼び出し・出力整合性ガードのパイプライン
- `lib/ljack/llm/client.rb` — `Async::HTTP` / `Net::HTTP` 両対応のローカル OpenAI 互換 HTTP クライアント
- `lib/ljack/llm/server_manager.rb` — `llama-server` の探索・起動・停止・自動モデル選択・CUDA バイナリ導入
- `lib/ljack/llm/prompt.rb` — 技術日本語校正用デフォルトシステムプロンプト
- `lib/ljack/text/masker.rb` — インラインコード/URL マスキング＆安全な復元
