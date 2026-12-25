# frozen_string_literal: true

require "spec_helper"

RSpec.describe Ljack::Pipeline do
  it "preserves inline code, backslashes, and URLs across rewriter" do
    stub_rewriter = ->(s) { s.sub("重要な点として、", "").sub("を使用することができます", "を使えます") }
    pipeline = described_class.new(Ljack::Config.new, rewriter: stub_rewriter)

    input = '重要な点として、`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使用することができます。'
    out = pipeline.transform(input)
    expect(out).to eq('`a\\0b` と `\&\\1` と `foo.することができます` と https://example.com/test を使えます。')
  end

  it "preserves markdown prefixes and skips short headings" do
    calls = []
    stub_rewriter = lambda do |s|
      calls << s
      s.sub("を使用することができます", "を使えます")
       .sub("を行う必要があります", "が必要です")
       .sub("を使用する必要があるのか", "を使う必要があるのか。")
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: stub_rewriter)

    expect(pipeline.transform("## 書き方の例")).to eq("## 書き方の例")
    expect(calls).to be_empty

    # Long clause-like headings (>= 12 chars) ARE naturalized while stripping any trailing period
    expect(pipeline.transform("### なぜこの設定を使用する必要があるのか")).to eq(
      "### なぜこの設定を使う必要があるのか"
    )

    expect(pipeline.transform("- この機能を使用することができます。")).to eq("- この機能を使えます。")
    expect(pipeline.transform("1. 設定を行う必要があります。")).to eq("1. 設定が必要です。")
    expect(pipeline.transform("   この機能を使用することができます。")).to eq("   この機能を使えます。")
    expect(pipeline.transform("  → この機能を使用することができます。")).to eq("  → この機能を使えます。")
  end

  it "preserves plain vs polite register" do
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
    pipeline = described_class.new(Ljack::Config.new, rewriter: register_flipping_rewriter)

    expect(pipeline.transform("1. 周辺 gem が puma のバージョンに上限を付けている")).to eq(
      "1. 周辺 gem が puma のバージョンに上限を付けている"
    )
    expect(pipeline.transform("- Unicorn は複数のプロセスで動きます。")).to eq(
      "- Unicorn は複数のプロセスで動きます。"
    )
    expect(pipeline.transform("この設定は本番環境でのみ有効である。")).to eq(
      "この設定は本番環境でのみ有効である。"
    )
    # Period-terminated noun fragments ARE allowed to gain natural polite predicates
    expect(pipeline.transform("- 大量URLのリンク切れチェック: ブックマーク数千件の生存確認など。")).to eq(
      "- 大量URLのリンク切れチェック: ブックマーク数千件のリンク切れ確認などが挙げられます。"
    )
    expect(pipeline.transform("- 自宅LANのスキャナ: 254台 × 数十ポートで約1万接続。")).to eq(
      "- 自宅LANのスキャナ: 254台 × 数十ポートで約1万接続になります。"
    )
  end

  it "ignores punctuation- or whitespace-only changes" do
    punct_rewriter = lambda do |s|
      case s
      when /頼って、/ then s.sub("頼って、", "頼って")
      when /似たことができます\z/ then "#{s}。"
      else s
      end
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: punct_rewriter)

    expect(
      pipeline.transform("Unicorn の `timeout` に頼って、詰まったリクエストを強制的に打ち切っていた場合は注意が必要です。")
    ).to eq(
      "Unicorn の `timeout` に頼って、詰まったリクエストを強制的に打ち切っていた場合は注意が必要です。"
    )
    expect(
      pipeline.transform("- Puma 6 以降の `out_of_band` フックで似たことができます")
    ).to eq(
      "- Puma 6 以降の `out_of_band` フックで似たことができます"
    )
  end

  it "rewrites markdown table cells while preserving table structure" do
    calls = []
    rewriter = lambda do |s|
      calls << s
      case s
      when "必要な版" then "必要なバージョン"
      when "推奨版" then "推奨バージョン"
      when /使用することができます/ then s.gsub("を使用することができます", "を使えます").gsub("使用することができます", "使えます")
      when /古い版では/ then s.sub("古い版", "古いバージョン")
      when /パイプ混入テスト/ then "壊れた | セルを出力します。"
      when /常体セルですますテスト/ then "常体セルなのに敬体に変えます。"
      else s
      end
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    # Separator lines, horizontal rules, and short non-calque cells bypass LLM with zero calls
    noop_lines = [
      "| 言語 | 役割 | 例 |",
      "| シグナル | Unicornのマスター | Pumaのマスター（クラスター） |",
      "|---|---|---|",
      ":--- | :---: | ---:",
      "言語 | 役割 | 例",
      "---",
      "***"
    ]
    noop_lines.each do |line|
      expect(pipeline.transform(line)).to eq(line)
    end
    expect(calls).to be_empty

    # Header edition calques ("必要な版", "推奨版") and multi-sentence cells are rewritten in-place
    expect(pipeline.transform("| gem | 現在 | 必要な版 | 推奨版 |")).to eq(
      "| gem | 現在 | 必要なバージョン | 推奨バージョン |"
    )

    row_multi = "| `a | b` | 設定を使用することができます。古い版では動きません | 備考\\|補足<br>この機能を使用することができます |"
    expect(pipeline.transform(row_multi)).to eq(
      "| `a | b` | 設定を使えます。古いバージョンでは動きません | 備考\\|補足<br>この機能を使えます |"
    )

    # Leading-pipe-less GFM table rows also preserve structure
    expect(pipeline.transform("webpacker | 4.2.2 | この設定を使用することができます")).to eq(
      "webpacker | 4.2.2 | この設定を使えます"
    )

    # Unescaped `|` injection or plain->polite drift inside a table cell safely falls back per cell
    guarded_row = "| ok | パイプ混入テストの長い説明文です。 | 常体セルですますテストの長い説明文。 |"
    expect(pipeline.transform(guarded_row)).to eq(guarded_row)
  end

  it "skips English-only prose and preserves markdown link delimiters" do
    calls = []
    pipeline = described_class.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    english_lines = [
      '- **2.7.0**: "Define `Type#cast` instead of deserialize to fix serialization issue."',
      "- [enumerize CHANGELOG](https://github.com/brainspec/enumerize/blob/master/CHANGELOG.md)",
      "Only `日本語` inside inline code"
    ]
    english_lines.each do |line|
      expect(pipeline.transform(line)).to eq(line)
    end
    expect(calls).to be_empty

    corrupting = lambda do |s|
      case s
      when /公式ドキュメント/ then "[[公式ドキュメント](__LJACK_PH_0__) を確認できます。"
      when /強調/ then "**強調*を確認できます。"
      when /引用/ then '"引用テキスト""を確認します。'
      else s
      end
    end
    guarded = described_class.new(Ljack::Config.new, rewriter: corrupting)

    link_line = "- [公式ドキュメント](https://example.com) を確認することができます。"
    expect(guarded.transform(link_line)).to eq(link_line)
    expect(guarded.transform("**強調**を確認できます。")).to eq("**強調**を確認できます。")
    expect(guarded.transform('"引用テキスト"を確認します。')).to eq('"引用テキスト"を確認します。')
  end

  it "skips short greetings below minimum length" do
    calls = []
    pipeline = described_class.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    ["お待たせしました。", "お待たせしました", "お疲れ様です。", "了解しました。"].each do |greeting|
      expect(pipeline.transform(greeting)).to eq(greeting)
    end
    expect(calls).to be_empty
  end

  it "allows word-order restructuring for numbers and ASCII terms" do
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
    pipeline = described_class.new(Ljack::Config.new, rewriter: reordering_rewriter)

    expect(pipeline.transform("Rails 8.1 には Ruby 3.2.0 以上が必要です(8.0 と同じ)。")).to eq(
      "Rails 8.1 を動かすには、(8.0 と同じく) Ruby 3.2.0 以上が必要です。"
    )
    expect(pipeline.transform("PostgreSQL と Redis の両方を先に起動してください。")).to eq(
      "Redis と PostgreSQL の両方を先に起動してください。"
    )
  end

  it "falls back to original when guards detect corrupted model output" do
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
    pipeline = described_class.new(Ljack::Config.new, rewriter: corrupting_rewriter)

    expect(pipeline.transform("文字サイズは32pxです。")).to eq("文字サイズは32pxです。")
    expect(pipeline.transform("この設定は保存できません。")).to eq("この設定は保存できません。")
    expect(pipeline.transform("Dockerを使えます。")).to eq("Dockerを使えます。")
    expect(pipeline.transform("CSSはWebページの言語です。")).to eq("CSSはWebページの言語です。")
    expect(pipeline.transform("たとえば次のような種類です。")).to eq("たとえば次のような種類です。")
    expect(pipeline.transform("正しい `foo` です。")).to eq("正しい `foo` です。")
    expect(pipeline.transform("特定の書き方やプロパティについて知りたいことがあれば聞いてください。")).to eq(
      "特定の書き方やプロパティについて知りたいことがあれば聞いてください。"
    )
    expect(pipeline.transform("この設定で問題ありませんか？")).to eq("この設定で問題ありませんか？")
    expect(pipeline.transform("完全に別物の技術解説テキストです。")).to eq("完全に別物の技術解説テキストです。")
  end

  it "allows deduplicating repeated ASCII terms, numbers, and double negations" do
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
    pipeline = described_class.new(Ljack::Config.new, rewriter: dedup_rewriter)

    expect(pipeline.transform("Ruby も上げる場合は、Rails とは分けて Ruby を先に上げます。")).to eq(
      "Ruby も上げる場合は、Rails とは分けて先に上げておく必要があります。"
    )
    expect(pipeline.transform("N+1 クエリが原因の場合、preload を入れると N+1 クエリの大半がなくなります。")).to eq(
      "原因が N+1 クエリの場合、preload を入れると大半が解消されます。"
    )
    expect(pipeline.transform("高負荷時にこの警告がログに出るのは決して珍しいことではありません。")).to eq(
      "高負荷時にこの警告がログに出ることはよくあります。"
    )
    expect(pipeline.transform("事前にスキーマを更新することなしに新バージョンへ切り替えることはできません。")).to eq(
      "新バージョンへ切り替える前にスキーマの更新が必要です。"
    )
  end

  it "logs guard rejections and dumps corpus JSONL" do
    Dir.mktmpdir do |dir|
      dump_path = File.join(dir, "corpus.jsonl")
      config = Ljack::Config.new(log_rewrites: true, dump_corpus_path: dump_path)
      bad_rewriter = ->(_s) { "文字サイズは16pxです。" }
      pipeline = described_class.new(config, rewriter: bad_rewriter)

      out = nil
      expect do
        out = pipeline.transform("文字サイズは32pxです。")
      end.to output(include("[ljack guard-rejected:numbers_changed]")).to_stderr

      expect(out).to eq("文字サイズは32pxです。")

      records = File.readlines(dump_path, encoding: "UTF-8").map { |l| JSON.parse(l) }
      expect(records.size).to eq(1)
      expect(records[0]["input"]).to eq("文字サイズは32pxです。")
      expect(records[0]["candidate"]).to eq("文字サイズは16pxです。")
      expect(records[0]["output"]).to eq("文字サイズは32pxです。")
      expect(records[0]["guard"]).to eq("numbers_changed")
    end
  end

  it "bypasses JSON payloads" do
    calls = []
    pipeline = described_class.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    json_title = '{"title":"UnicornからPumaへの移行"}'
    expect(pipeline.transform(json_title)).to eq(json_title)
    expect(calls).to be_empty
  end

  it "preserves colon topic labels without splitting inside parens or inline code" do
    seen_inputs = []
    stub_rewriter = lambda do |s|
      seen_inputs << s
      s.sub("自作の負荷試験ツール", "勝手に変更")
       .sub("を使用することができます", "を使えます")
       .sub("使用することができます", "使えます")
       .sub("を変更することができます", "を変更できます")
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: stub_rewriter)

    item1 = "1. 自作の負荷試験ツール: ローカルのサーバーに数千の接続を張って使用することができます。"
    expect(pipeline.transform(item1)).to eq(
      "1. 自作の負荷試験ツール: ローカルのサーバーに数千の接続を張って使えます。"
    )
    expect(seen_inputs.last).to eq("ローカルのサーバーに数千の接続を張って使用することができます。")

    bold_item = "- **スレッド安全性**: クラス変数を使用することができます。"
    expect(pipeline.transform(bold_item)).to eq("- **スレッド安全性**: クラス変数を使えます。")

    bold_colon_inside = "- **スレッド安全性:** クラス変数を使用することができます。"
    expect(pipeline.transform(bold_colon_inside)).to eq("- **スレッド安全性:** クラス変数を使えます。")

    # Must NOT split on ": " inside parentheses or inline code
    in_parens = "設定（例: 本番環境）を変更することができます。"
    expect(pipeline.transform(in_parens)).to eq("設定（例: 本番環境）を変更できます。")
    expect(seen_inputs.last).to eq("設定（例: 本番環境）を変更することができます。")

    in_code = "`foo: bar` を使用することができます。"
    expect(pipeline.transform(in_code)).to eq("`foo: bar` を使えます。")
  end

  it "allows idiomatic one-naturalization while blocking real numeric drops" do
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
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    expect(pipeline.transform("1つの原因として、キャッシュの不整合があります。")).to eq(
      "原因の一つとして、キャッシュの不整合があります。"
    )
    expect(pipeline.transform("1つのアプローチとして、非同期キューへ切り出す方法もあります。")).to eq(
      "非同期キューへ切り出す方法もあります。"
    )
    expect(pipeline.transform("1度キャッシュを削除してから再起動します。")).to eq(
      "一度キャッシュを削除してから再起動します。"
    )

    # Genuine numeric "1" units (1スレッド, 1秒) must still be strictly protected
    expect(pipeline.transform("1スレッドで順番にリクエストを処理します。")).to eq(
      "1スレッドで順番にリクエストを処理します。"
    )
    expect(pipeline.transform("タイムアウトは1秒に設定されています。")).to eq(
      "タイムアウトは1秒に設定されています。"
    )
  end

  it "enforces standalone 1-sentence ASCII conservation, clause accusatives, and prevent-polarity" do
    rewriter = lambda do |s|
      case s
      when /古いPIDファイル/ then "古いPIDファイルが残っているため、デーモンを再起動できません。"
      when /アクセストークンの生存確認/ then "アクセストークンが有効かを確認してからAPIを呼び出します。"
      when /もしこのRedisのキャッシュTTL/ then "このTTLが長すぎると、古いデータが表示され続ける問題が起きます。"
      when /ロック待ち。\z/ then "主なボトルネックはディスクI/Oとロック待ちです。"
      else s
      end
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    expect(pipeline.transform("古いPIDファイルが残っているという事実がデーモンの再起動を妨げています。")).to eq(
      "古いPIDファイルが残っているため、デーモンを再起動できません。"
    )
    expect(pipeline.transform("アクセストークンの生存確認を行ってからAPIを呼び出します。")).to eq(
      "アクセストークンが有効かを確認してからAPIを呼び出します。"
    )
    # Dropping a non-repeated ASCII identifier ("Redis") in a single sentence is strictly rejected
    expect(
      pipeline.transform("もしこのRedisのキャッシュTTLが長すぎると、古いデータが表示され続けるという問題が起きます。")
    ).to eq(
      "もしこのRedisのキャッシュTTLが長すぎると、古いデータが表示され続けるという問題が起きます。"
    )
    expect(pipeline.transform("主なボトルネックはディスクI/Oとロック待ち。")).to eq(
      "主なボトルネックはディスクI/Oとロック待ちです。"
    )
  end

  it "skips trailing-colon lead-in lines without calling LLM" do
    calls = []
    pipeline = described_class.new(Ljack::Config.new, rewriter: ->(s) { calls << s; "MUTATED" })

    expect(pipeline.transform("移行前の `config/unicorn.rb` の例:")).to eq("移行前の `config/unicorn.rb` の例:")
    expect(pipeline.transform("移行後の `config/puma.rb`:")).to eq("移行後の `config/puma.rb`:")
    expect(calls).to be_empty
  end

  it "protects mentioned/literal corner-bracket quotes while naturalizing emphasis clauses inside quotes" do
    rewriter = lambda do |s|
      s.gsub("を使用することができます", "を使えます")
       .gsub("使用することができます", "使えます")
       .gsub("を使用する必要があるのか", "を使う必要があるのか")
       .gsub("設定の書き換えを行うこと", "設定を変更すること")
       .gsub("をクリックすることによって", "をクリックすると")
       .sub(/(__LJACK_PH_\d+__)という/, '\1 という')
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    # 1. Mention / specimen / UI label / error message / before-after quotes stay 100% verbatim
    quoted_example = "「～することができます」のような、英語をそのまま訳したような表現です。"
    expect(pipeline.transform(quoted_example)).to eq(quoted_example)

    meta_phrase = "「処理で使用することができます」という硬い表現はそのまま残りました。"
    expect(pipeline.transform(meta_phrase)).to eq(meta_phrase)

    before_after = "「設定を使用することができます」は「設定を使えます」に変わります。"
    expect(pipeline.transform(before_after)).to eq(before_after)

    nested_quote = "「`foo` や『サブ項目を使用することができます』を使用することができます」という例です。"
    expect(pipeline.transform(nested_quote)).to eq(nested_quote)

    ui_action = "「保存を使用することができます」ボタンをクリックすることによって設定を使用することができます。"
    expect(pipeline.transform(ui_action)).to eq(
      "「保存を使用することができます」ボタンをクリックすると設定を使えます。"
    )

    # 2. Claude's emphasis / clause-framing quotes ARE naturalized inside 「...」!
    emphasis_q = "ここでは「なぜこの設定を使用する必要があるのか」を順番に解説します。"
    expect(pipeline.transform(emphasis_q)).to eq(
      "ここでは「なぜこの設定を使う必要があるのか」を順番に解説します。"
    )

    emphasis_with_code = "一番の要点は「`puma.rb` で設定の書き換えを行うこと」です。"
    expect(pipeline.transform(emphasis_with_code)).to eq(
      "一番の要点は「`puma.rb` で設定を変更すること」です。"
    )

    direct_speech_suggestion = "担当者には「ステージング環境でこの機能を使用することができます」と連絡してください。"
    expect(pipeline.transform(direct_speech_suggestion)).to eq(
      "担当者には「ステージング環境でこの機能を使えます」と連絡してください。"
    )

    # 3. Cleanly dropping unnecessary scare-quotes as a balanced pair is allowed,
    #    while broken unbalanced brackets (e.g. 「...｜) are strictly rejected.
    unquoting_pipeline = described_class.new(
      Ljack::Config.new,
      rewriter: ->(_s) { "どのgemをどのバージョンに上げる必要があるかを調査しました。" }
    )
    expect(unquoting_pipeline.transform("「どのgemをどの版に上げる必要があるか」を調査しました。")).to eq(
      "どのgemをどのバージョンに上げる必要があるかを調査しました。"
    )

    broken_bracket_pipeline = described_class.new(
      Ljack::Config.new,
      rewriter: ->(_s) { "ここでは「なぜこの設定を使う必要があるのか｜を順番に解説します。" }
    )
    expect(broken_bracket_pipeline.transform(emphasis_q)).to eq(emphasis_q)
  end

  it "allows Katakana naturalizations without vocabulary whitelists" do
    rewriter = lambda do |s|
      case s
      when /推奨な版/
        "推奨バージョンは3.2以上です。"
      when /背景ジョブ/
        "重い処理はバックグラウンドジョブで実行してください。"
      else
        s
      end
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    expect(pipeline.transform("推奨な版は3.2以上です。")).to eq("推奨バージョンは3.2以上です。")
    expect(pipeline.transform("重い処理は背景ジョブで実行してください。")).to eq(
      "重い処理はバックグラウンドジョブで実行してください。"
    )
  end

  it "preserves GFM task checkboxes, priority markers, and allows HTTP status + エラー naturalization" do
    rewriter = lambda do |s|
      case s
      when /使用のたびに/ then "使用するたびにローテーションされる"
      when /その失効がコミット/ then "再利用するとセッション全体が失効し、失効がコミットされている"
      when /401を返して/ then "失効をコミットしてから401エラーを返してください。"
      else s
      end
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    expect(pipeline.transform("- [ ] ★ 使用のたびにローテーションされる")).to eq(
      "- [ ] ★ 使用するたびにローテーションされる"
    )
    expect(pipeline.transform("- [x] 再利用するとセッション全体が失効し、その失効がコミットされている")).to eq(
      "- [x] 再利用するとセッション全体が失効し、失効がコミットされている"
    )
    expect(pipeline.transform("失効をコミットしてから401を返してください。")).to eq(
      "失効をコミットしてから401エラーを返してください。"
    )
  end

  it "preserves whole-line bold framing, parenthetical periods, and predicative quotes" do
    calls = []
    rewriter = lambda do |s|
      calls << s
      s.gsub("ロールバックされ得る", "ロールバックされる可能性がある")
       .gsub("を使用することができます", "を使えます")
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: rewriter)

    # Noun-only bold subheadings skip LLM completely
    expect(pipeline.transform("**実装ミス（クライアント）**")).to eq("**実装ミス（クライアント）**")
    expect(calls).to be_empty

    # Numbered bold headings unwrap `**1. ...**` cleanly
    expect(pipeline.transform("**1. 課金後にロールバックされ得る**")).to eq(
      "**1. 課金後にロールバックされる可能性がある**"
    )

    # StreamRewriter keeps `。**` attached and keeps periods inside `（...）` intact
    md = "- **固定値を使用することができます。** 補足（PostgreSQL 9.5+。SQLiteも可）を確認してください。"
    rewritten_md = Ljack::Markdown::StreamRewriter.rewrite(
      md,
      transformer: pipeline.method(:transform)
    )
    expect(rewritten_md).to eq(
      "- **固定値を使えます。** 補足（PostgreSQL 9.5+。SQLiteも可）を確認してください。"
    )

    # Short predicative quote `は「スキップしない」です。` and `「...」という誤解` stay masked
    corrupting = described_class.new(
      Ljack::Config.new,
      rewriter: ->(s) { s.sub("スキップしない", "勝手に改変").sub("ブラウザでのみ動く", "勝手に改変") }
    )
    expect(corrupting.transform("作者の回答は「スキップしない」です。")).to eq("作者の回答は「スキップしない」です。")
    expect(corrupting.transform("### 「Clientはブラウザでのみ動く」という誤解")).to eq(
      "### 「Clientはブラウザでのみ動く」という誤解"
    )

    # Blind placeholder `環境` suffix is stripped on non-environment code spans (`KEY=0`), kept on `` `production` ``
    env_adder = described_class.new(
      Ljack::Config.new,
      rewriter: ->(s) { s.sub("判定は環境変数の有無だけなので、", "環境変数が設定されているかどうかだけで判定されるため、").gsub(/(__LJACK_PH_\d+__)[ \t]*/, '\1 環境') }
    )
    expect(env_adder.transform("判定は環境変数の有無だけなので、`SECRET_KEY_BASE_DUMMY=0` でも有効になります。")).to eq(
      "環境変数が設定されているかどうかだけで判定されるため、`SECRET_KEY_BASE_DUMMY=0` でも有効になります。"
    )
    expect(env_adder.transform("ステージングを `production` 相当で動かします。")).to eq(
      "ステージングを `production` 環境相当で動かします。"
    )
  end

  it "blocks unreplaced Kanji-term drops and register/request flips" do
    bad_rewriter = lambda do |s|
      case s
      when /リクエスト中の/ then "リクエスト中の__LJACK_PH_0__や__LJACK_PH_1__"
      when /本番サーバーの起動時に/ then "本番サーバーで設定すると、コンテナごとに異なる鍵が生成されます。"
      when /例外にならないことを確認するテスト/ then "その他、productionでも例外にならないテストが追加されています。"
      when /アクセス権は別問題/ then "トークンが有効でも、対象リソースへのアクセス権は別問題です。"
      when /失効リストをRedisなどで確認します/ then "許容できなければ、__LJACK_PH_0__ の失効リストをRedisなどで確認してください。"
      else s
      end
    end
    pipeline = described_class.new(Ljack::Config.new, rewriter: bad_rewriter)

    [
      "- リクエスト中の`ENV`の変更や`Dir.chdir`",
      "本番サーバーの起動時に設定すると、コンテナごとに違う鍵が生成されます。",
      "ほかには、productionでも例外にならないことを確認するテストが追加されています。",
      "- トークンが有効でも、対象リソースへのアクセス権は別問題。",
      "許容できなければ、`sid` の失効リストをRedisなどで確認します。"
    ].each do |line|
      expect(pipeline.transform(line)).to eq(line)
    end
  end
end
