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
    assert_empty calls, "Headings must bypass the rewriter"

    assert_equal "- この機能を使えます。", pipeline.transform("- この機能を使用することができます。")
    assert_equal "1. 設定が必要です。", pipeline.transform("1. 設定を行う必要があります。")
    assert_equal "   この機能を使えます。", pipeline.transform("   この機能を使用することができます。")
    assert_equal "  → この機能を使えます。", pipeline.transform("  → この機能を使用することができます。")
  end

  def test_preserves_plain_vs_polite_register
    register_flipping_rewriter = lambda do |s|
      case s
      when /上限を付けている/ then "周辺 gem が puma のバージョン上限を設定しています"
      when /動きます/ then "Unicorn は複数のプロセスで動く"
      else s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: register_flipping_rewriter)

    assert_equal(
      "1. 周辺 gem が puma のバージョンに上限を付けている",
      pipeline.transform("1. 周辺 gem が puma のバージョンに上限を付けている")
    )
    assert_equal(
      "- Unicorn は複数のプロセスで動きます。",
      pipeline.transform("- Unicorn は複数のプロセスで動きます。")
    )
  end

  def test_ignores_punctuation_or_whitespace_only_changes
    punct_rewriter = lambda do |s|
      case s
      when /頼って、/ then s.sub("頼って、", "頼って")
      when /似たことができます\z/ then "#{s}。"
      else s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: punct_rewriter)

    assert_equal(
      "Unicorn の `timeout` に頼って、詰まったリクエストを強制的に打ち切っていた場合は注意が必要です。",
      pipeline.transform("Unicorn の `timeout` に頼って、詰まったリクエストを強制的に打ち切っていた場合は注意が必要です。")
    )
    assert_equal(
      "- Puma 6 以降の `out_of_band` フックで似たことができます",
      pipeline.transform("- Puma 6 以降の `out_of_band` フックで似たことができます")
    )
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
    assert_empty calls, "Markdown tables and horizontal rules must bypass the rewriter"
  end

  def test_skips_english_only_prose_and_preserves_markdown_link_delimiters
    calls = []
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    english_lines = [
      '- 2.7.0: "Define `Type#cast` instead of deserialize to fix serialization issue."',
      "- [enumerize CHANGELOG](https://github.com/brainspec/enumerize/blob/master/CHANGELOG.md)",
      "Only `日本語` inside inline code"
    ]
    english_lines.each do |line|
      assert_equal line, pipeline.transform(line)
    end
    assert_equal(
      '- 2.7.0: "Define `Type#cast` instead of deserialize to fix serialization issue."',
      pipeline.transform('- **2.7.0**: "Define `Type#cast` instead of deserialize to fix serialization issue."')
    )
    assert_empty calls, "Lines without Japanese prose must bypass the rewriter"

    corrupting = lambda do |s|
      case s
      when /公式ドキュメント/ then "[[公式ドキュメント](__LJACK_PH_0__) を確認できます。"
      when /強調/ then '**強調**を確認できます。'
      when /引用/ then '"引用テキスト""を確認します。'
      else s
      end
    end
    guarded = Ljack::Pipeline.new(Ljack::Config.new, rewriter: corrupting)

    link_line = "- [公式ドキュメント](https://example.com) を確認することができます。"
    assert_equal link_line, guarded.transform(link_line)
    assert_equal "強調を確認できます。", guarded.transform("強調を確認できます。")
    assert_equal '"引用テキスト"を確認します。', guarded.transform('"引用テキスト"を確認します。')
  end

  def test_strips_bold_across_prose_headings_tables_and_preserves_code
    calls = []
    stub_rewriter = lambda do |s|
      calls << s
      s.sub("することができます", "できます")
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter)

    assert_equal "スレッドセーフに設定できます。", pipeline.transform("**スレッドセーフ**に設定することができます。")
    assert_equal "## 重要な注意点", pipeline.transform("## **重要な注意点**")
    assert_equal "注意点:", pipeline.transform("**注意点**:")
    assert_equal "| 項目 | `**kwargs` | 説明 |", pipeline.transform("| **項目** | `**kwargs` | **説明** |")
    assert_equal "Python の `**kwargs` や `bundle update` を使います。", pipeline.transform("Python の `**kwargs` や **`bundle update`** を使います。")
    assert_equal "計算式は a ** b ** c のようになります。", pipeline.transform("計算式は a ** b ** c のようになります。")
    assert_equal "***", pipeline.transform("***")
    # Headings, short lines, tables, and horizontal rules must not hit the LLM rewriter
    assert_equal 3, calls.length
    assert_equal "スレッドセーフに設定することができます。", calls[0]
  end

  def test_skips_short_greetings_below_min_length
    calls = []
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    ["お待たせしました。", "お待たせしました", "お疲れ様です。", "了解しました。"].each do |greeting|
      assert_equal greeting, pipeline.transform(greeting)
    end
    assert_empty calls
  end

  def test_allows_word_order_restructuring_for_numbers_and_ascii_terms
    reordering_rewriter = lambda do |s|
      case s
      when /Rails 8\.1/
        "Rails 8.1 を動かすには、(8.0 と同じく) Ruby 3.2.0 以上が必要です。"
      when /PostgreSQL と Redis/
        "Redis と PostgreSQL の両方を先に起動してください。"
      else
        s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: reordering_rewriter)

    assert_equal(
      "Rails 8.1 を動かすには、(8.0 と同じく) Ruby 3.2.0 以上が必要です。",
      pipeline.transform("Rails 8.1 には Ruby 3.2.0 以上が必要です(8.0 と同じ)。")
    )
    assert_equal(
      "Redis と PostgreSQL の両方を先に起動してください。",
      pipeline.transform("PostgreSQL と Redis の両方を先に起動してください。")
    )
  end

  def test_guards_fall_back_to_original_when_model_corrupts_output
    corrupting_rewriter = lambda do |s|
      case s
      when /32px/ then "文字サイズは16pxです。"
      when /保存できません/ then "この設定は保存できます。"
      when /Docker/ then "Devckerを使えます。"
      when /CSS/ then "CSSSはWebページの言語です。"
      when /種類です/ then "たとえば such なものがあります。"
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
    assert_equal "たとえば次のような種類です。", pipeline.transform("たとえば次のような種類です。")
    assert_equal "正しい `foo` です。", pipeline.transform("正しい `foo` です。")
    assert_equal(
      "特定の書き方やプロパティについて知りたいことがあれば聞いてください。",
      pipeline.transform("特定の書き方やプロパティについて知りたいことがあれば聞いてください。")
    )
    assert_equal "この設定で問題ありませんか？", pipeline.transform("この設定で問題ありませんか？")
    assert_equal "完全に別物の技術解説テキストです。", pipeline.transform("完全に別物の技術解説テキストです。")
  end
end
