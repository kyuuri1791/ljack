# frozen_string_literal: true

module Ljack
  module Llm
    module Prompt
      KEEP_MARKER = "✓"
      REWRITE_PREFIX = "→"
      # Exact single-token ID for "✓" in Qwen3 tokenizer (no BPE merges exist with trailing bytes)
      QWEN3_KEEP_TOKEN_ID = 143_617

      DEFAULT_SYSTEM_PROMPT = "技術解説の日本語に翻訳調や不自然な直訳表現・ひらがな過多・同一文内のくどい反復があれば、意味・文末の態やニュアンス・コード・数値を保ったまま自然な日本語に推敲し、先頭に「→」を付けて1文のみ出力してください。すでに自然な文は「✓」のみを出力してください。"
    end
  end
end
