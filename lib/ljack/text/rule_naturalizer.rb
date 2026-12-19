# frozen_string_literal: true

module Ljack
  module Text
    # Pure Ruby, Ractor-shareable rule-based Japanese naturalizer.
    # Removes common LLM English-to-Japanese translationese ("Claude-isms").
    module RuleNaturalizer
      RULES = [
        # Specific translationese verb forms (must precede generic rule)
        [/を行う必要があります/, "が必要です"],
        [/を行うことができます/, "できます"],
        [/を実行することができます/, "を実行できます"],
        [/を使用することができます/, "を使えます"],
        [/を利用することができます/, "を使えます"],
        [/を確認することができます/, "を確認できます"],
        [/を取得することができます/, "を取得できます"],
        [/を作成することができます/, "を作成できます"],
        [/することが可能です/, "できます"],
        [/することが可能になります/, "できるようになります"],
        [/することができます/, "できます"],
        [/という点において/, "の点で"],
        [/という観点において/, "の観点から"],
        [/において重要なのは/, "で重要なのは"],
        [/に関して言えば/, "については"],
        [/することによって/, "することで"],
        [/することにより/, "することで"],
        [/であるため、/, "なので、"],
        [/であるため/, "なので"],

        # Mechanical filler openers
        [/\A重要な点として、/, ""],
        [/\A注目すべきは、/, ""],
        [/\A特筆すべきは、/, ""],
        [/\A特筆すべき点として、/, ""],
        [/\A興味深いことに、/, ""],
        [/\A結論から言うと、/, "結論として、"],

        # Redundant punctuation spacing after Japanese punctuation
        [/([。、！？])[ \t]+/, '\1']
      ].freeze

      Ractor.make_shareable(RULES) if defined?(Ractor) && Ractor.respond_to?(:make_shareable)

      module_function

      def call(text)
        return text if text.nil? || text.empty?

        result = text.dup
        RULES.each do |pattern, replacement|
          result.gsub!(pattern, replacement)
        end
        result
      end
    end
  end
end
