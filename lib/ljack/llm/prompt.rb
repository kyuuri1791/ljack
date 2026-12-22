# frozen_string_literal: true

module Ljack
  module Llm
    module Prompt
      KEEP_MARKER = "✓"
      REWRITE_PREFIX = "→"
      # Exact single-token ID for "✓" in Qwen3 tokenizer (no BPE merges exist with trailing bytes)
      QWEN3_KEEP_TOKEN_ID = 143_617

      DEFAULT_SYSTEM_PROMPT = "技術解説の日本語に翻訳調や不自然な表現・ひらがな過多・くどい反復があれば、意味やコード・数値を保ったまま自然な日本語に推敲し、先頭に「→」を付けて<target>の1文のみ（タグなし）を出力してください。<context>がある場合は前文脈として参照してください。すでに自然な文は「✓」のみを出力してください。"

      module_function

      def resolve(system_prompt)
        return DEFAULT_SYSTEM_PROMPT if system_prompt.nil? || system_prompt.strip.empty?

        system_prompt
      end
    end
  end
end
