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
      s.sub("を使用することができます", "を使えます")
       .sub("を行う必要があります", "が必要です")
       .sub("を使用する必要があるのか", "を使う必要があるのか。")
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter)

    assert_equal "## 書き方の例", pipeline.transform("## 書き方の例")
    assert_empty calls, "Short noun headings must bypass the rewriter"

    # Long clause-like headings (>= 12 chars) ARE naturalized while stripping any trailing period
    assert_equal(
      "### なぜこの設定を使う必要があるのか",
      pipeline.transform("### なぜこの設定を使用する必要があるのか")
    )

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
      when /である。\z/ then "この設定は本番環境でのみ有効です。"
      when /生存確認など。\z/ then "ブックマーク数千件のリンク切れ確認などが挙げられます。"
      when /約1万接続。\z/ then "254台 × 数十ポートで約1万接続になります。"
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
    assert_equal(
      "この設定は本番環境でのみ有効である。",
      pipeline.transform("この設定は本番環境でのみ有効である。")
    )
    # Period-terminated noun fragments ARE allowed to gain natural polite predicates
    assert_equal(
      "- 大量URLのリンク切れチェック: ブックマーク数千件のリンク切れ確認などが挙げられます。",
      pipeline.transform("- 大量URLのリンク切れチェック: ブックマーク数千件の生存確認など。")
    )
    assert_equal(
      "- 自宅LANのスキャナ: 254台 × 数十ポートで約1万接続になります。",
      pipeline.transform("- 自宅LANのスキャナ: 254台 × 数十ポートで約1万接続。")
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
      '- **2.7.0**: "Define `Type#cast` instead of deserialize to fix serialization issue."',
      "- [enumerize CHANGELOG](https://github.com/brainspec/enumerize/blob/master/CHANGELOG.md)",
      "Only `日本語` inside inline code"
    ]
    english_lines.each do |line|
      assert_equal line, pipeline.transform(line)
    end
    assert_empty calls, "Lines without Japanese prose must bypass the rewriter"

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

  def test_allows_deduplicating_repeated_ascii_terms_numbers_and_double_negations
    dedup_rewriter = lambda do |s|
      case s
      when /Ruby も上げる場合/
        "Ruby も上げる場合は、Rails とは分けて先に上げておく必要があります。"
      when /N\+1 クエリ/
        "原因が N+1 クエリの場合、preload を入れると大半が解消されます。"
      when /珍しいことではありません/
        "高負荷時にこの警告がログに出ることはよくあります。"
      when /なしに新バージョンへ/
        "新バージョンへ切り替える前にスキーマの更新が必要です。"
      else
        s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: dedup_rewriter)

    assert_equal(
      "Ruby も上げる場合は、Rails とは分けて先に上げておく必要があります。",
      pipeline.transform("Ruby も上げる場合は、Rails とは分けて Ruby を先に上げます。")
    )
    assert_equal(
      "原因が N+1 クエリの場合、preload を入れると大半が解消されます。",
      pipeline.transform("N+1 クエリが原因の場合、preload を入れると N+1 クエリの大半がなくなります。")
    )
    assert_equal(
      "高負荷時にこの警告がログに出ることはよくあります。",
      pipeline.transform("高負荷時にこの警告がログに出るのは決して珍しいことではありません。")
    )
    assert_equal(
      "新バージョンへ切り替える前にスキーマの更新が必要です。",
      pipeline.transform("事前にスキーマを更新することなしに新バージョンへ切り替えることはできません。")
    )
  end

  def test_logs_guard_rejections_and_dumps_corpus_jsonl
    require "tmpdir"

    Dir.mktmpdir do |dir|
      dump_path = File.join(dir, "corpus.jsonl")
      config = Ljack::Config.new(log_rewrites: true, dump_corpus_path: dump_path)
      bad_rewriter = ->(_s) { "文字サイズは16pxです。" }
      pipeline = Ljack::Pipeline.new(config, rewriter: bad_rewriter)

      out = nil
      _stdout, err = capture_io do
        out = pipeline.transform("文字サイズは32pxです。")
      end

      assert_equal "文字サイズは32pxです。", out
      assert_includes err, "[ljack guard-rejected:numbers_changed]"

      records = File.readlines(dump_path, encoding: "UTF-8").map { |l| JSON.parse(l) }
      assert_equal 1, records.size
      assert_equal "文字サイズは32pxです。", records[0]["input"]
      assert_equal "文字サイズは16pxです。", records[0]["candidate"]
      assert_equal "文字サイズは32pxです。", records[0]["output"]
      assert_equal "numbers_changed", records[0]["guard"]
    end
  end

  def test_bypasses_json_payloads_and_guards_double_accusative_and_hedging_drop
    calls = []
    stub_rewriter = lambda do |s, ctx|
      calls << [s, ctx]
      case s
      when /jemalloc/
        "jemallocを使うかを__LJACK_PH_0__を検討してください。"
      when /ほぼ見つからない/
        "この種の不具合は通常のテストでは見つからないため、負荷テストが必要です。"
      when /logrotateの見直し/
        "同じシグナルでも意味が異なるため、デプロイスクリプトやsystemd、logrotateを見直しが必要です。"
      when /最小構成を書くことも/
        "それに合わせて最小構成を書ることもできます。"
      when /共有して使うことも/
        "同じ設定を共有して使えることもできます。"
      else
        s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter)

    json_title = '{"title":"UnicornからPumaへの移行"}'
    assert_equal json_title, pipeline.transform(json_title)
    assert_empty calls, "JSON object payloads must bypass the LLM completely"

    disjunctive = "jemallocの利用か`MALLOC_ARENA_MAX=2`を検討してください。"
    assert_equal disjunctive, pipeline.transform(disjunctive)

    hedged = "この種の不具合は通常のテストではほぼ見つからないため、負荷テストが必要です。"
    assert_equal hedged, pipeline.transform(hedged)

    nominal_req = "同じシグナルでも意味が異なるため、デプロイスクリプトやsystemd、logrotateの見直しが必要です。"
    assert_equal nominal_req, pipeline.transform(nominal_req)

    nominal_suit = "数千の同時接続を張りっぱなしにするWebSocketやチャットサーバーの検証に向きます。"
    stub_suit = Ljack::Pipeline.new(Ljack::Config.new, rewriter: ->(_s) { "数千の同時接続を張りっぱなしにするWebSocketやチャットサーバーを検証に向きます。" })
    assert_equal nominal_suit, stub_suit.transform(nominal_suit)

    okurigana = "それに合わせて最小構成を書くこともできます。"
    assert_equal okurigana, pipeline.transform(okurigana)

    double_pot = "同じ設定を共有して使うこともできます。"
    assert_equal double_pot, pipeline.transform(double_pot)
  end

  def test_preserves_colon_topic_labels_without_splitting_inside_parens_or_code
    seen_inputs = []
    stub_rewriter = lambda do |s|
      seen_inputs << s
      s.sub("自作の負荷試験ツール", "勝手に変更")
       .sub("を使用することができます", "を使えます")
       .sub("使用することができます", "使えます")
       .sub("を変更することができます", "を変更できます")
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: stub_rewriter)

    item1 = "1. 自作の負荷試験ツール: ローカルのサーバーに数千の接続を張って使用することができます。"
    assert_equal(
      "1. 自作の負荷試験ツール: ローカルのサーバーに数千の接続を張って使えます。",
      pipeline.transform(item1)
    )
    assert_equal "ローカルのサーバーに数千の接続を張って使用することができます。", seen_inputs.last

    bold_item = "- **スレッド安全性**: クラス変数を使用することができます。"
    assert_equal "- **スレッド安全性**: クラス変数を使えます。", pipeline.transform(bold_item)

    bold_colon_inside = "- **スレッド安全性:** クラス変数を使用することができます。"
    assert_equal "- **スレッド安全性:** クラス変数を使えます。", pipeline.transform(bold_colon_inside)

    # Must NOT split on ": " inside parentheses or inline code
    in_parens = "設定（例: 本番環境）を変更することができます。"
    assert_equal "設定（例: 本番環境）を変更できます。", pipeline.transform(in_parens)
    assert_equal "設定（例: 本番環境）を変更することができます。", seen_inputs.last

    in_code = "`foo: bar` を使用することができます。"
    assert_equal "`foo: bar` を使えます。", pipeline.transform(in_code)
  end

  def test_allows_idiomatic_one_naturalization_while_blocking_real_numeric_drops
    rewriter = lambda do |s|
      case s
      when /1つの原因/ then "原因の一つとして、キャッシュの不整合があります。"
      when /1つのアプローチ/ then "非同期キューへ切り出す方法もあります。"
      when /1度キャッシュ/ then "一度キャッシュを削除してから再起動します。"
      when /1スレッド/ then "スレッドで順番にリクエストを処理します。"
      when /1秒/ then "タイムアウトは秒に設定されています。"
      else s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: rewriter)

    assert_equal(
      "原因の一つとして、キャッシュの不整合があります。",
      pipeline.transform("1つの原因として、キャッシュの不整合があります。")
    )
    assert_equal(
      "非同期キューへ切り出す方法もあります。",
      pipeline.transform("1つのアプローチとして、非同期キューへ切り出す方法もあります。")
    )
    assert_equal(
      "一度キャッシュを削除してから再起動します。",
      pipeline.transform("1度キャッシュを削除してから再起動します。")
    )

    # Genuine numeric "1" units (1スレッド, 1秒) must still be strictly protected
    assert_equal(
      "1スレッドで順番にリクエストを処理します。",
      pipeline.transform("1スレッドで順番にリクエストを処理します。")
    )
    assert_equal(
      "タイムアウトは1秒に設定されています。",
      pipeline.transform("タイムアウトは1秒に設定されています。")
    )
  end

  def test_context_ascii_dedup_clause_accusative_and_prevent_polarity
    rewriter = lambda do |s, _ctx = nil|
      case s
      when /古いPIDファイル/ then "古いPIDファイルが残っているため、デーモンを再起動できません。"
      when /アクセストークンの生存確認/ then "アクセストークンが有効かを確認してからAPIを呼び出します。"
      when /もしこのRedisのキャッシュTTL/ then "このTTLが長すぎると、古いデータが表示され続ける問題が起きます。"
      when /ロック待ち。\z/ then "主なボトルネックはディスクI/Oとロック待ちです。"
      else s
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: rewriter)

    assert_equal(
      "古いPIDファイルが残っているため、デーモンを再起動できません。",
      pipeline.transform("古いPIDファイルが残っているという事実がデーモンの再起動を妨げています。")
    )
    assert_equal(
      "アクセストークンが有効かを確認してからAPIを呼び出します。",
      pipeline.transform("アクセストークンの生存確認を行ってからAPIを呼び出します。")
    )
    # Dropping "Redis" is permitted ONLY when "Redis" was already established in prior context
    assert_equal(
      "もしこのRedisのキャッシュTTLが長すぎると、古いデータが表示され続けるという問題が起きます。",
      pipeline.transform("もしこのRedisのキャッシュTTLが長すぎると、古いデータが表示され続けるという問題が起きます。")
    )
    assert_equal(
      "このTTLが長すぎると、古いデータが表示され続ける問題が起きます。",
      pipeline.transform(
        "もしこのRedisのキャッシュTTLが長すぎると、古いデータが表示され続けるという問題が起きます。",
        context: ["RedisのキャッシュTTLを300秒に設定しています。"]
      )
    )
    assert_equal(
      "主なボトルネックはディスクI/Oとロック待ちです。",
      pipeline.transform("主なボトルネックはディスクI/Oとロック待ち。")
    )
  end

  def test_skips_colon_leadins_and_guards_causative_tendency_and_discourse_cues
    calls = []
    rewriter = lambda do |s|
      calls << s
      case s
      when /メモリが増えやすい/ then "メモリを増やす場合は、jemallocを検討します。"
      when /systemdなどに管理させます/ then "フォアグラウンドで起動してsystemdなどに管理します。"
      when /次のような、プロセス内/ then "プロセス内で共有される可変状態が問題になります。"
      when /後者は、Puma 7/ then "これは、Puma 7で名前が変更されています。"
      when /任意の箇所で例外/ then "例外を発生させることで状態が壊れる可能性があるためです。"
      else "MUTATED"
      end
    end
    pipeline = Ljack::Pipeline.new(Ljack::Config.new, rewriter: rewriter)

    # Trailing-colon lead-in lines must bypass LLM with zero calls
    assert_equal "移行前の `config/unicorn.rb` の例:", pipeline.transform("移行前の `config/unicorn.rb` の例:")
    assert_equal "移行後の `config/puma.rb`:", pipeline.transform("移行後の `config/puma.rb`:")
    assert_empty calls

    assert_equal(
      "メモリが増えやすい場合は、jemallocを検討します。",
      pipeline.transform("メモリが増えやすい場合は、jemallocを検討します。")
    )
    assert_equal(
      "フォアグラウンドで起動してsystemdなどに管理させます。",
      pipeline.transform("フォアグラウンドで起動してsystemdなどに管理させます。")
    )
    assert_equal(
      "次のような、プロセス内で共有される可変状態が問題になります。",
      pipeline.transform("次のような、プロセス内で共有される可変状態が問題になります。")
    )
    assert_equal(
      "後者は、Puma 7で名前が変更されています。",
      pipeline.transform("後者は、Puma 7で名前が変更されています。")
    )
    assert_equal(
      "任意の箇所で例外を発生させるため、状態が壊れる可能性があるからです。",
      pipeline.transform("任意の箇所で例外を発生させるため、状態が壊れる可能性があるからです。")
    )
  end
end
