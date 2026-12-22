# frozen_string_literal: true

module Ljack
  module Llm
    module Prompt
      DEFAULT_SYSTEM_PROMPT = "技術解説の日本語に翻訳調や不自然な表現・ひらがな過多・くどい反復があれば、意味やコード・数値を保ったまま自然な日本語に推敲してください。<context>がある場合は前文脈として参照し、<target>の1文のみ（タグなし）を出力してください。すでに自然な文はそのまま出力してください。"

      module_function

      def resolve(system_prompt)
        return DEFAULT_SYSTEM_PROMPT if system_prompt.nil? || system_prompt.strip.empty?

        system_prompt
      end
    end
  end
end
