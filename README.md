# ljack

手元で動く軽量なモデルを使って、追加の LLM API コストなしで日本語を補正するローカルプロキシ gem です。

Claude Code の `ANTHROPIC_BASE_URL` を差し替えて、ストリーミング出力中の日本語テキストをローカル LLM（`llama-server` + 専用 LoRA）で自然な日本語に書き換えます。

## インストールと起動

Ruby 3.2 以上が必要です（Apple Silicon Mac M2 以降、または Linux / WSL2 + NVIDIA GPU [VRAM 6GB 以上・CUDA 12 対応] 推奨）。

```bash
# 1. gem をインストール
gem install ljack

# 2. プロキシ起動（初回のみ llama-server・ベースモデル・専用 LoRA を ~/.cache/ljack/ へ自動取得、2回目以降はオフライン起動）
ljack serve --log-rewrites
```

別ターミナルで Claude Code を起動します：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 claude
```

## モデル・オプション

デフォルトでは `Qwen3-4B-Instruct-2507 (Q6_K)` + 専用 LoRA アダプタを使用し、ストリーミング中の直前 2 文を前文脈（`<context>`）として参照しながら 1 文ずつ校正します。任意のローカル GGUF モデルや LoRA に差し替えることもできます。

```bash
ljack serve --rewrite-bias 0.2 --log-rewrites
ljack serve --model /path/to/model.gguf --lora /path/to/lora.gguf
```

`--rewrite-bias FLOAT`（デフォルト: `-0.4`）で書き換えの積極度を調整できます（`0.0`〜`1.0` に上げるとより積極的に推敲、`-0.6`〜`-1.2` に下げると自然な文をさらに控えめに高速スルー）。

## アーキテクチャ

```text
Claude Code (ANTHROPIC_BASE_URL=http://127.0.0.1:8787)
  │
  ▼
[Async::HTTP::Server / Client (Non-blocking Fibers)]
  ├─ thinking・コードファイル編集・内部検索ツール・通常のシェルコマンドは素通し
  ├─ チャット応答（SSE text_delta / 非SSE JSON）
  ├─ MCP ツール引数（esa の記事タイトル/body_md/message、Slack、Notion、GitHub 等）をストリーミング JSON 校正
  ├─ 対話・プラン・ドキュメント（AskUserQuestion、ExitPlanMode、.md/.mdx/.txt の Write / Edit）
  └─ Bash の PR / Issue / Commit 本文（gh pr/issue/release の --title/--body・ヒアドキュメント、git commit -m）
       │
       ▼
  [Ljack::Markdown::StreamRewriter]
    └─ 文単位（。！？\n、テーブル行は行単位）バッファリング・コードフェンス（```/~~~/インデント/4連+）保護
       │
       ▼
  [Ljack::Pipeline]
    ├─ Stage 1: Markdown 接頭辞・テーブルセル分離（短い見出し・表区切り線・水平線・JSON はスキップ）・インラインコード/URL マスキング
    ├─ Stage 2: Ljack::Llm::Client → ローカル llama-server（Metal / CUDA）
    │    • Qwen3-4B-Instruct-2507 (Q6_K) + 専用 LoRA アダプタ
    │    • 直前 1〜2 文のスライディング前文脈参照 + システムプロンプト KV キャッシュ再利用 + n-gram 推測デコード
    └─ Stage 3: 出力整合性ガード（プレースホルダ・英字技術語・数値・文末極性・常体/敬体・依頼/疑問・二重助詞・程度副詞・反復検知）＋復元
```

## テスト・動作確認

```bash
cd ~/ljack
bundle exec rspec
```
