# frozen_string_literal: true

require_relative "test_helper"

class PipelineTest < Minitest::Test
  def setup
    @config = Ljack::Config.new(enable_rules: true, enable_onnx: false)
    @pipeline = Ljack::Pipeline.new(@config)
  end

  def teardown
    @pipeline.shutdown
  end

  def test_rule_transform_preserves_inline_code_backslashes_and_urls
    input = '重要な点として、`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使用することができます。'
    out = @pipeline.transform(input)
    assert_equal '`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使えます。', out
  end

  def test_preserves_markdown_prefixes_and_headings
    assert_equal "## 書き方の例", @pipeline.transform("## 書き方の例")
    assert_equal "- この機能を使えます。", @pipeline.transform("- 重要な点として、この機能を使用することができます。")
    assert_equal "1. 設定が必要です。", @pipeline.transform("1. 設定を行う必要があります。")
  end

  def test_onnx_output_integrity_guards
    # Rejects mutated numbers, flipped negation polarity, and mutated ASCII tech terms
    refute @pipeline.send(:valid_onnx_output?, "文字サイズは16pxです。", "文字サイズは32pxです。", [])
    refute @pipeline.send(:valid_onnx_output?, "この設定は保存できます。", "この設定は保存できません。", [])
    refute @pipeline.send(:valid_onnx_output?, "Devckerを使えます。", "Dockerを使えます。", [])
    refute @pipeline.send(:valid_onnx_output?, "壊れた __LAAAK_PH_0__", "正しい __LJACK_PH_0__", ["`foo`"])

    # Accepts valid rewrites preserving placeholders, ASCII terms, numbers, and polarity
    assert @pipeline.send(:valid_onnx_output?, "文字サイズは32pxです。", "文字サイズは32pxです。", [])
    assert @pipeline.send(:valid_onnx_output?, "この設定は保存できません。", "この設定は保存できません。", [])
    assert @pipeline.send(:valid_onnx_output?, "Dockerを使えます。", "Dockerを使用できます。", [])
    assert @pipeline.send(:valid_onnx_output?, "__LJACK_PH_0__ を使えます。", "__LJACK_PH_0__ を使用できます。", ["`foo`"])
  end
end
