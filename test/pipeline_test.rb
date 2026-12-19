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

  def test_bypasses_markdown_tables_and_horizontal_rules
    calls = []
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    table_lines = [
      "| 言語 | 役割 | 例 |",
      "|---|---|---|",
      "| HTML | 中身と構造 | 「これは見出し」「これは段落」 |",
      "言語 | 役割 | 例",
      "---|---|---",
      "---",
      "***"
    ]

    table_lines.each do |line|
      assert_equal line, pipeline.transform(line)
    end
    assert_empty calls, "Markdown tables and horizontal rules must bypass the Seq2Seq model"
  end

  def test_skips_english_only_prose_and_preserves_markdown_link_delimiters
    calls = []
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    english_lines = [
      '- **2.7.0**: "Define `Type#cast` instead of deserialize to fix serialization issue."',
      "- [enumerize CHANGELOG](https://github.com/brainspec/enumerize/blob/master/CHANGELOG.md)",
      "Only `日本語` inside inline code"
    ]
    english_lines.each do |line|
      assert_equal line, pipeline.transform(line)
    end
    assert_empty calls, "Lines without Japanese prose must bypass the Seq2Seq model"

    # Even on Japanese lines, corrupted Markdown brackets/bold/quotes must fall back
    corrupting = lambda do |s|
      case s
      when /公式ドキュメント/ then "[[公式ドキュメント](__LJACK_PH_0__) を確認できます。"
      when /強調/ then '**強調*を確認できます。'
      when /引用/ then '"引用テキスト""を確認します。'
      else s
      end
    end
    guarded = Ljack::Pipeline.new(Ljack::Config.new, rewriter: corrupting)

    link_line = "- [公式ドキュメント](https://example.com) を確認することができます。"
    assert_equal link_line, guarded.transform(link_line)
    assert_equal "**強調**を確認できます。", guarded.transform("**強調**を確認できます。")
    assert_equal '"引用テキスト"を確認します。', guarded.transform('"引用テキスト"を確認します。')
  end

  def test_skips_short_greetings_below_min_length
    calls = []
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    ["お待たせしました。", "お待たせしました", "お疲れ様です。", "了解しました。"].each do |greeting|
      assert_equal greeting, pipeline.transform(greeting)
    end
    assert_empty calls
  end

  def test_guards_fall_back_to_original_when_model_corrupts_output
    corrupting_rewriter = lambda do |s|
      case s
      when /32px/ then "文字サイズは16pxです。"
      when /保存できません/ then "この設定は保存できます。"
      when /Docker/ then "Devckerを使えます。"
      when /CSS/ then "CSSSはWebページの言語です。"
      when /__LJACK_PH_0__/ then "壊れた __LAAAK_PH_0__"
      when /聞いてください/ then "特定の書き方やプロパティについて知りたいことがあることがあります。"
      when /問題ありませんか/ then "この設定は問題ないです。"
      when /完全に別物/ then "今日はとても良い天気ですね。"
      else s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: corrupting_rewriter)

    assert_equal "文字サイズは32pxです。", pipeline.transform("文字サイズは32pxです。")
    assert_equal "この設定は保存できません。", pipeline.transform("この設定は保存できません。")
    assert_equal "Dockerを使えます。", pipeline.transform("Dockerを使えます。")
    assert_equal "CSSはWebページの言語です。", pipeline.transform("CSSはWebページの言語です。")
    assert_equal "正しい `foo` です。", pipeline.transform("正しい `foo` です。")
    assert_equal(
      "特定の書き方やプロパティについて知りたいことがあれば聞いてください。",
      pipeline.transform("特定の書き方やプロパティについて知りたいことがあれば聞いてください。")
    )
    assert_equal "この設定で問題ありませんか？", pipeline.transform("この設定で問題ありませんか？")
    assert_equal "完全に別物の技術解説テキストです。", pipeline.transform("完全に別物の技術解説テキストです。")
  end
end
