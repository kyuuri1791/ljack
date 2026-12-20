# frozen_string_literal: true

module Ljack
  module Llm
    module Prompt
      DEFAULT_SYSTEM_PROMPT = "英語直訳調（翻訳調）の不自然な表現があれば自然な技術日本語に直し、すでに自然なら1文字も変えずそのまま出力してください。"

      module_function

      def resolve(system_prompt)
        return DEFAULT_SYSTEM_PROMPT if system_prompt.nil? || system_prompt.strip.empty?

        system_prompt
      end
    end
  end
end
