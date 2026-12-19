# frozen_string_literal: true

require_relative "test_helper"

class PipelineTest < Minitest::Test
  def test_masking_preserves_inline_code_backslashes_and_urls_across_rewriter
    stub_rewriter = ->(s) { s.sub("重要な点として、", "").sub("を使用することができます", "を使えます") }
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter)

    input = '重要な点として、`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使用することができます。'
    out = pipeline.transform(input)
    assert_equal '`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使えます。', out
  end

  def test_preserves_markdown_prefixes_and_skips_headings
    calls = []
    stub_rewriter = lambda do |s|
      calls << s
      s.sub("を使用することができます", "を使えます").sub("を行う必要があります", "が必要です")
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter)

    assert_equal "## 書き方の例", pipeline.transform("## 書き方の例")
    assert_empty calls, "Headings must bypass the Seq2Seq rewriter"

    assert_equal "- この機能を使えます。", pipeline.transform("- この機能を使用することができます。")
    assert_equal "1. 設定が必要です。", pipeline.transform("1. 設定を行う必要があります。")
  end

  def test_guards_fall_back_to_original_when_model_corrupts_output
    corrupting_rewriter = lambda do |s|
      case s
      when /32px/ then "文字サイズは16pxです。"
      when /保存できません/ then "この設定は保存できます。"
      when /Docker/ then "Devckerを使えます。"
      when /__LJACK_PH_0__/ then "壊れた __LAAAK_PH_0__"
      else s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: corrupting_rewriter)

    assert_equal "文字サイズは32pxです。", pipeline.transform("文字サイズは32pxです。")
    assert_equal "この設定は保存できません。", pipeline.transform("この設定は保存できません。")
    assert_equal "Dockerを使えます。", pipeline.transform("Dockerを使えます。")
    assert_equal "正しい `foo` です。", pipeline.transform("正しい `foo` です。")
  end
end
