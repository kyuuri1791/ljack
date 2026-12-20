# ljack

手元で動く軽量なモデルを使って、追加の LLM API コストなしで日本語を補正するローカルプロキシ gem です。

Claude Code の `ANTHROPIC_BASE_URL` を差し替えて、ストリーミング出力中の日本語テキストをローカル LLM（`llama-server` + 専用 LoRA）で自然な日本語に書き換えます。

## インストールと起動

Ruby 3.2 以上が必要です（Apple Silicon Mac M2 以降、または Linux / WSL2 + NVIDIA GPU [VRAM 6GB 以上・CUDA 12 対応] 推奨）。

```bash
# 1. gem をインストール
git clone https://github.com/kyuuri1791/ljack.git
cd ljack
bundle install
bundle exec rake install

# 2. llama-server・ベースモデル・専用 LoRA を ~/.cache/ljack/ へ取得（初回のみ）
ljack setup

# 3. プロキシ起動（ローカルキャッシュのみでオフライン起動）
ljack serve --log-rewrites
```

別ターミナルで Claude Code を起動します：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

## モデル・オプション

デフォルトでは `Qwen3-4B-Instruct-2507 (Q4_K_M)` + 専用 LoRA アダプタを使用します。任意のローカル GGUF モデルや LoRA に差し替えることもできます。

```bash
ljack serve --model /path/to/model.gguf --lora /path/to/lora.gguf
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
    ├─ Stage 1: Markdown 接頭辞・インデント分離（見出し・テーブル・水平線スキップ）・インラインコード/URL マスキング
    ├─ Stage 2: Ljack::Llm::Client → ローカル llama-server（Metal / CUDA）
    │    • Qwen3-4B-Instruct-2507 (Q4_K_M) + 専用 LoRA アダプタ
    │    • システムプロンプト KV キャッシュ再利用 + n-gram 推測デコード（ngram-simple）
    └─ Stage 3: 出力整合性ガード（プレースホルダ・英字技術語・数値・文末否定・常体/敬体・依頼/疑問・反復検知）＋復元
```

## テスト・動作確認

```bash
cd ~/ljack
bundle exec rake test
```

## 主なファイル構成

- `lib/ljack/proxy/server.rb` — `Async::HTTP::Server` / `Client` によるストリーミング SSE リバースプロキシ
- `lib/ljack/sse/parser.rb`, `lib/ljack/sse/stream_rewriter.rb` — SSE パーサ・文単位バッファ・CommonMark コードフェンス/`tool_use` バイパス状態機械
- `lib/ljack/pipeline.rb` — マスキング・ローカル LLM 呼び出し・出力整合性ガードのパイプライン
- `lib/ljack/llm/client.rb` — `Async::HTTP` / `Net::HTTP` 両対応のローカル LLM HTTP クライアント
- `lib/ljack/llm/server_manager.rb` — `llama-server` の探索・起動・停止・LoRA 自動取得・バイナリ導入
- `lib/ljack/llm/prompt.rb` — システムプロンプト定義
- `lib/ljack/text/masker.rb` — インラインコード/URL マスキング＆安全な復元
