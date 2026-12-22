#!/usr/bin/env python3
"""
Offline evaluation benchmark for ljack's local LLM + LoRA Japanese proofreader.

Measures rewrite recall and naturalness across:
  1. HOLDOUT_REWRITES (32 probes): Held-out user feedback sentences from v0.7.1-v0.7.6
  2. UNSEEN_CLAUDE_PROBES (45 probes): Real-world Claude translationese / subtle unnaturalness
     patterns NOT copied from CURATED_REWRITES templates (tests true generalization!)
  3. KEEP_PROBES (20 probes): Already-natural Japanese tech sentences (tests false-positive / corruption rate)

Uses only Python standard library modules and drives local `llama-server` directly,
mirroring `Ljack::Pipeline` masking and output integrity guards.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Current default prompt vs updated prompt can be passed via --system-prompt
LEGACY_SYSTEM_PROMPT = (
    "英語直訳調（翻訳調）の不自然な表現があれば自然な技術日本語に直し、"
    "すでに自然なら1文字も変えずそのまま出力してください。"
)

DEFAULT_SYSTEM_PROMPT = (
    "技術解説の日本語に翻訳調や不自然な表現・ひらがな過多・くどい反復があれば、"
    "意味やコード・数値を保ったまま自然な日本語に推敲してください。"
    "<context>がある場合は前文脈として参照し、<target>の1文のみ（タグなし）を出力してください。"
    "すでに自然な文はそのまま出力してください。"
)

# 1. Existing held-out rewrite probes (32 sentences)
HOLDOUT_REWRITES = [
    "いちばん大きな違いは、リクエストを並行して処理する方法です。",
    "Rails 8.1 には Ruby 3.2.0 以上が必要です(8.0 と同じ)。",
    "Ruby も上げる場合は、Rails とは分けて Ruby を先に上げます。",
    "`activerecord < 8.1` や `rails ~> 8.0.0` のように上限を書いている gem があると、`bundle update rails` が解決できずに止まります。",
    "たとえば次のような種類です。",
    "なお、true/false の定義でも 2.6.1 と 2.7.0 で正常に動いたのは、試した環境が SQLite だったからです。",
    "D[f](a) という書き方は、Ruby の文法がそもそも受け付けません。",
    "最新の版にアップデートしてください。",
    "これは文字列の生の値として保存されます。",
    "例外を握りつぶすと処理が静かに壊れることがあります。",
    "既存レコードにデフォルト値をバックフィルするマイグレーションが必要です。",
    "文字の大きさを32pxに設定することができます。",
    "2. 既存レコードをバッチで更新する(バックフィル)",
    "既存レコードをバッチで更新する(バックフィル)",
    "アプリ側のコードが「値が nil でも動く状態」になってからバックフィルし、その後で NOT NULL を付けると安全です。",
    "デプロイの順番: アプリ側のコードが「値が nil でも動く状態」になってからバックフィルし、その後で NOT NULL を付けると安全です。",
    "だいたいこの設定で問題なく動きます。",
    "ログをわかりやすく整理しておくと、原因がすぐわかります。",
    "かんたんに試せて、あたらしい機能もすこしずつ導入できます。",
    "エラーの原因がわからないときは、まずログをみつけるのがむずかしいです。",
    "テスト用のファイルをつくって、このオプションをつかってみてください。",
    "リロード（開発環境でコード変更後に定数を捨てて読み直す処理）は、それ自体はスレッドセーフではありません。",
    "重い処理は背景ジョブで実行してください。",
    "子テーブルへの INSERT/UPDATE で親行に共有ロック(S)がかかり、親の更新と衝突する",
    "EXPLAIN でロック対象の行数が絞り込めているか確認します。",
    "ギャップロックが原因の場合、READ COMMITTED にするとギャップロックの大半がなくなります。",
    "MySQLのエラー文にもある通り、デッドロックは「完全にゼロにはできない」前提で、リトライで吸収するのが定石です。",
    "ネストしたトランザクションの内側でrescueしないでください。最外側でリトライする必要があります。",
    "最外側でリトライする必要があります。",
    "リトライ対象の処理は冪等にし、副作用は after_commit に寄せる",
    "innodb_print_all_deadlocks を有効にし、発生件数をAPMやログ監視で継続的に追う",
    "SHOW ENGINE INNODB STATUS の LATEST DETECTED DEADLOCK 部分と該当するRailsコードを貼ってもらえれば、具体的にどの処理同士がぶつかっているかを一緒に特定できます。",
]

# 2. Broad unseen real-world Claude unnaturalness benchmark (45 sentences across 8 categories)
UNSEEN_CLAUDE_PROBES = [
    # [A] 受動態・無生物主語の直訳 ("is used to", "allows you to", "causes", "prevents")
    "このオプションは、タイムアウト時間を指定するために使用されます。",
    "このフラグを有効にすることで、古いキャッシュを自動的に破棄することが可能になります。",
    "インデックスの追加は、検索クエリのレイテンシを劇的に削減します。",
    "欠落した環境変数がアプリケーションの起動失敗を引き起こしています。",
    "コネクションプールの導入は、リクエストごとの接続オーバーヘッドを回避します。",
    "このガード条件は、不正なペイロードがDBに書き込まれることを防止します。",
    # [B] 冗長な機能動詞・形式名詞 ("〜の作成を行う", "〜という可能性", "〜という事実")
    "デプロイ前にマイグレーションファイルの検証とバックアップの取得を行ってください。",
    "ワーカープロセス内でメモリリークが発生しているという可能性があります。",
    "まずは再現用の最小限のテストケースの作成を行うのが近道です。",
    "非同期キューへ切り出すというアプローチを取ることで応答速度が改善します。",
    "古いロックファイルが残っているという事実が再起動を妨げています。",
    "起動時に設定ファイルの構文チェックの実施を行っています。",
    # [C] 英語の前置詞句・副詞句・慣用句の直訳 ("In terms of", "configured to", "almost all", "rule of thumb")
    "メモリ効率の観点から見ると、ストリームで逐次処理する方が有利です。",
    "デフォルトでは、ワーカーのタイムアウトは60秒に構成されています。",
    "ほとんどすべてのユースケースにおいて、標準の設定のままで問題ありません。",
    "経験則として、DBの接続数はCPUコア数の2倍程度から調整を始めます。",
    "最終的に、遅延の原因はDNSの名前解決にあることが判明しました。",
    "表面上は正常に見えますが、裏側ではリトライが頻発しています。",
    # [D] Claude 特有のフィラー・お節介フレーズ ("Great question!", "Simply put", "Let's ... together")
    "良い質問ですね！この挙動はトランザクション分離レベルに関係しています。",
    "簡単に言うと、キャッシュキーの衝突が原因で古いデータが返っています。",
    "念のため言っておくと、このコマンドは既存のテーブルを一度削除します。",
    "何か他に不明な点があれば、いつでも遠慮なくお知らせください。",
    "ログの出力結果を貼っていただければ、原因を一緒に掘り下げてみましょう。",
    # [E] くどい代名詞・同一名詞の反復 ("your own", "if X ... that X ...", "it")
    "あなた自身のローカル環境に合わせて `.env` を編集する必要があります。",
    "クエリが遅い場合、そのクエリがインデックスを使っているか確認してください。",
    "キャッシュが壊れている場合は、一度キャッシュを削除してから再起動します。",
    "ワーカーがクラッシュした場合、そのワーカーはsupervisorによって自動的に再起動されます。",
    "この設定は開発環境では有効ですが、本番環境ではそれは無効になります。",
    "設定ファイルを変更したら、設定ファイルを保存してからプロセスを再起動してください。",
    # [F] 助詞のねじれ・不要な強調カギ括弧・英語コロケーション直訳
    "ここでは「なぜデッドロックが発生するのか」を順番に解説します。",
    "フラグを「有効」に変更してからマイグレーションを流してください。",
    "長時間ロックを保持すると、他のスレッドのコネクションを飢餓状態にします。",
    "この1行の変更がスループットに大きな違いを生みます。",
    "バグを早期にキャッチするためにCIで静的解析を走らせます。",
    "このオプションは既存のコードベースに対して破壊的な変更をもたらします。",
    # [G] 二重否定・比較・数量表現の直訳 ("not uncommon", "without ... cannot", "more than necessary")
    "高負荷時にこの警告がログに出るのは決して珍しいことではありません。",
    "事前にスキーマを更新することなしに新バージョンへ切り替えることはできません。",
    "バッファを大きくしすぎると、必要以上に多くのメモリを消費してしまいます。",
    "可能な限り早い段階で入力値のバリデーションを行うべきです。",
    "少なくとも2つのレプリカを別アベイラビリティゾーンに配置する必要があります。",
    # [H] 技術文書でのひらがな過多（未登録だった頻出語も含む）
    "かならず事前にステージング環境で動作確認をしてから反映してください。",
    "くわしいオプションの一覧は公式ドキュメントを参照してください。",
    "おなじ設定ファイルを複数のコンテナで共有してつかうことができます。",
    "ログの量が多すぎるときは、出力レベルをかえてすこし絞ってみてください。",
    "原因をはやめにしらべて、影響がひろがる前にバグをなおします。",
]

# 3. Natural Japanese sentences that should NOT be corrupted (20 probes)
KEEP_PROBES = [
    "特定の書き方やプロパティについて知りたいことがあれば聞いてください。",
    "日本語版のドキュメントを参照してください。",
    "ベータ版の機能なので仕様が変わる場合があります。",
    "お待たせしました。",
    "データが消えるので、2.7 以前より悪化しています。",
    "ほとんどの場合はデフォルト設定のまま動きます。",
    "重い処理はバックグラウンドジョブで実行してください。",
    "Unicorn は複数のプロセスで動きます。",
    "スレッド数の最適値はアプリの I/O 待ちの割合で大きく変わります。",
    "移行で特に気をつけたいのは、スレッド安全性、コネクションプール、タイムアウトの扱い、デプロイ手順の4点です。",
    "スキーマ変更の前にテーブルのバックアップを取得しておきます。",
    "エラーログに「Deadlock found」と記録されています。",
    "本番環境(production)でのみ有効になる設定です。",
    "タイムアウト(5秒)を超えると例外が発生します。",
    "捕まえる例外クラスをできるだけ絞る",
    "テーブルを長時間ロックしない",
    "事前にバックアップを取っておくと安心です。",
    "このツールはmacOSとLinuxに対応しています。",
    "原因がロック競合の場合、トランザクションを短くすると大半が解消されます。",
    "ログを貼ってもらえれば、原因を特定できます。",
]

# Masking & Pipeline guard simulation matching lib/ljack/pipeline.rb
INLINE_CODE_RE = re.compile(r"`+[^`]+`+")
URL_RE = re.compile(r"https?://[^\s\)\]>」』】]+")
MARKDOWN_PREFIX_RE = re.compile(r"\A([ \t]*(?:\#{1,6}[ \t]+|[-*+][ \t]+|\d+\.[ \t]+|>[ \t]+|[→⇒▶▸・][ \t]+)|[ \t]+)")
TOPIC_LABEL_RE = re.compile(r"\A(\*\*[^*\n、。，．！？!?]{1,35}:\*\*[ \t]+|[^:：\n、。，．！？!?]{1,35}(?:(?::[ \t]+)|(?:：[ \t]*)))")
SENTENCE_PREDICATE_LABEL_RE = re.compile(r"(?:です|ます|でした|ました|ません|ください|でしょう)\Z")
ASCII_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]{1,}")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
NEGATION_RE = re.compile(r"(?:ない|ません|できません|できない|ありません|禁止|不可|不要|非対応|無効)(?:[。！!？?]|です|か|が|の|ので|ため|よ|ね|\Z)")
TERMINAL_NEGATION_RE = re.compile(r"(?:ない|ません|できません|できない|ありません|禁止|不可|不要|非対応|無効)(?:[（(][^）)\n]+[）)])?(?:です)?[。！!？?ねよ]*\Z")
DOUBLE_NEGATION_RE = re.compile(r"(?:(?:ない|ず|なしに|なく|ぬ).*(?:ない|ません|ありません|できません|できない)|(?:わけ|こと|もの)では(?:ない|ありません)|(?:珍しく|少なく|悪く|難しく|不思議では)(?:ない|ありません)|ざるを得ない|ほかない)")
NEGATIVE_SEMANTIC_CUE_RE = re.compile(r"(?:ない|ません|ず|ぬ|防|避|解消|抑|禁|不可|不要|非|未|無|難|無理|失敗|エラー|必須|必要|制限|省略|除)")
POLITE_ENDING_RE = re.compile(r"(?:です|ます|ません|でした|ました|ください|ましょう|でしょうか)(?:[（(][^）)\n]+[）)])?[。！!？?ねよ]*\Z")
FRAGMENT_PERIOD_ALLOW_RE = re.compile(r"(?:[一-龥ァ-ヶA-Za-z0-9％%＞>」』】）)]|など|のみ|だけ|ほど|くらい|ぐらい|ごろ|前後|程度|未満|以上|以下|以内)。\Z")
REQUEST_ENDING_RE = re.compile(r"(?:ください|ましょう)[。！!]?\Z")
QUESTION_ENDING_RE = re.compile(r"(?:[？?]|(?:でしょうか|ますか|ですか)[。]?)\Z")
PUNCTUATION_ONLY_RE = re.compile(r"[、。,\s]")
STUTTER_RE = re.compile(r"(.{2,12}?)\1")
DOUBLE_ACCUSATIVE_RE = re.compile(
    r"かを[^、。，．\n]{0,40}?を(?:[ぁ-んァ-ヶ一-龥]{1,10}(?:する|します|して|した|できる|できます|ください)|検討|確認|検証|選択|指定|使用|利用|設定|変更|追加|削除|実行|試)"
)
SAHEN_GUARD_NOUNS = "見直し|確認|検証|更新|設定|変更|修正|調査|調整|削除|追加|作成|検討|対策|対応|移行|導入|実装|再起動|初期化|監視|計測|比較|分析|設計|運用|管理|処理|実行|取得|保存"
BROKEN_ACCUSATIVE_NOMINAL_RE = re.compile(
    rf"を(?:{SAHEN_GUARD_NOUNS})(?:が(?:必要|必須|重要|不可欠)|に(?:向[きく]|適し|かか|要す|使|利用|対応|伴|よる|より|よって)|の(?:際|前|後|ため|対象|結果|有無))"
)
BROKEN_OKURIGANA_RE = re.compile(r"[書聞描置働防稼泳急呼運遊学読飲休進組住試押貸示使買扱洗従伴](?:る|れる|られる)")
DOUBLE_POTENTIAL_RE = re.compile(
    r"(?:使える|書ける|読める|動かせる|減らせる|防げる|試せる|選べる|作れる|見つけられる|調べられる|直せる|変えられる|消せる|止められる|省ける|避けられる|抑えられる)こと[がもは]でき"
)
HEDGING_PRESERVE_RE = re.compile(r"(?:ほぼ|ほとんど|大体|大抵|概ね|あまり)")
THINK_BLOCK_RE = re.compile(r"\A<think>.*?</think>\s*", re.DOTALL)
CONTEXT_LEAK_RE = re.compile(r"\A<context>.*?</context>\s*", re.DOTALL)
TARGET_WRAP_RE = re.compile(r"\A<target>\s*(.*?)\s*</target>\Z", re.DOTALL)

# 4. Real-world continuous stream regression probes (Unicorn -> Puma explanation stream)
REALWORLD_STREAM_PROBES = [
    '{"title":"UnicornからPumaへの移行"}',
    "最大の違いは並行処理モデルです。",
    "Unicornは1プロセスで1リクエスト、Pumaは1プロセス内の複数スレッドで複数リクエストを処理します。",
    "次のような、スレッド間で共有される可変状態を探します。",
    "この種の不具合は通常のテストではほぼ見つからないため、コード確認と並行負荷テストが必要です。",
    "DB全体の最大接続数は、概ね「サーバー数 × workers × pool」です。",
    "Sidekiqなどの分も加えて、DBの上限に収まるか確認してください。",
    "スレッド数を増やすと、1プロセスあたりのメモリは増える傾向があります。",
    "jemallocの利用か`MALLOC_ARENA_MAX=2`を検討してください。",
    "Rails 5.2以降では、Active Recordの切断と再接続を手書きする必要は通常ありません。",
    "安定するまでUnicornの設定を残しておくと、すぐに切り戻せます。",
    "スレッドを増やしてスループットが伸びずp99だけが悪化するなら、増やしすぎです。",
    "- 大量URLのリンク切れチェック: ブックマーク数千件の生存確認など。",
    "- 自宅LANのスキャナ: 254台 × 数十ポートで約1万接続。",
    "- 自作サーバーの負荷試験: 1スレッドを1ユーザーに見立て、「ログイン → 数秒考える → 操作」を素直な逐次コードで書けます。",
    "数千の同時接続を張りっぱなしにするWebSocketやチャットサーバーの検証に向きます。",
    "- 並行処理のバグ出し: ロックやDBのトランザクション、コネクションプールに数千スレッドをぶつけて、競合やデッドロックを炙り出します。",
]


def mask_text(body: str):
    placeholders = []

    def repl_code(m):
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"__LJACK_PH_{idx}__"

    masked = INLINE_CODE_RE.sub(repl_code, body)
    masked = URL_RE.sub(repl_code, masked)
    return masked, placeholders


def unmask_text(text: str, placeholders: list[str]) -> str:
    out = text
    for idx, orig in enumerate(placeholders):
        out = out.replace(f"__LJACK_PH_{idx}__", orig)
    return out


def strip_ph(text: str, placeholders: list[str]) -> str:
    s = text
    for idx in range(len(placeholders)):
        s = s.replace(f"__LJACK_PH_{idx}__", "")
    return s


def char_precision(candidate: str, source: str) -> float:
    if not candidate:
        return 1.0
    counts = {}
    for ch in source:
        counts[ch] = counts.get(ch, 0) + 1
    matched = 0
    for ch in candidate:
        if counts.get(ch, 0) > 0:
            matched += 1
            counts[ch] -= 1
    return matched / len(candidate)


def validate_output(candidate: str, masked: str, placeholders: list[str], legacy_guards: bool = False) -> tuple[bool, str]:
    if not candidate or not candidate.strip():
        return False, "empty"
    for idx in range(len(placeholders)):
        if f"__LJACK_PH_{idx}__" not in candidate:
            return False, "missing_placeholder"

    cm = strip_ph(masked, placeholders)
    cc = strip_ph(candidate, placeholders)

    if legacy_guards:
        if sorted(ASCII_TERM_RE.findall(cm)) != sorted(ASCII_TERM_RE.findall(cc)):
            return False, "ascii_multiset"
        if sorted(NUMBER_RE.findall(cm)) != sorted(NUMBER_RE.findall(cc)):
            return False, "number_multiset"
        if bool(NEGATION_RE.search(cm)) != bool(NEGATION_RE.search(cc)):
            return False, "negation_polarity"
    else:
        # Relaxed recall-friendly guards matching updated lib/ljack/pipeline.rb
        if set(ASCII_TERM_RE.findall(cm)) != set(ASCII_TERM_RE.findall(cc)):
            return False, "ascii_terms_changed"
        if set(NUMBER_RE.findall(cm)) != set(NUMBER_RE.findall(cc)):
            return False, "numbers_changed"
        if not DOUBLE_NEGATION_RE.search(cm):
            src_neg = bool(TERMINAL_NEGATION_RE.search(cm))
            cand_neg = bool(TERMINAL_NEGATION_RE.search(cc))
            if src_neg and not cand_neg and not NEGATIVE_SEMANTIC_CUE_RE.search(cc):
                return False, "polarity_inverted"
            if not src_neg and cand_neg and not NEGATIVE_SEMANTIC_CUE_RE.search(cm) and not DOUBLE_NEGATION_RE.search(cc):
                return False, "polarity_inverted"

    src_pol = bool(POLITE_ENDING_RE.search(cm))
    cand_pol = bool(POLITE_ENDING_RE.search(cc))
    if src_pol != cand_pol:
        if legacy_guards or (src_pol and not cand_pol) or not FRAGMENT_PERIOD_ALLOW_RE.search(cm.strip()):
            return False, "polite_register"
    if bool(REQUEST_ENDING_RE.search(cm)) and not bool(REQUEST_ENDING_RE.search(cc)):
        return False, "request_mood"
    if bool(QUESTION_ENDING_RE.search(cm)) and not bool(QUESTION_ENDING_RE.search(cc)):
        return False, "question_mood"

    if (
        cm.count("[") != cc.count("[")
        or cm.count("]") != cc.count("]")
        or cm.count('"') != cc.count('"')
        or len(re.findall(r"\*\*", cm)) != len(re.findall(r"\*\*", cc))
    ):
        return False, "markdown_delimiters"

    if cm != cc and PUNCTUATION_ONLY_RE.sub("", cm) == PUNCTUATION_ONLY_RE.sub("", cc):
        return False, "punctuation_only"

    for m in STUTTER_RE.finditer(cc):
        unit = m.group(1)
        if f"{unit}{unit}" not in cm:
            return False, f"stutter:{unit}"

    if not legacy_guards:
        if not DOUBLE_ACCUSATIVE_RE.search(cm) and DOUBLE_ACCUSATIVE_RE.search(cc):
            return False, "double_accusative"
        if not BROKEN_ACCUSATIVE_NOMINAL_RE.search(cm) and BROKEN_ACCUSATIVE_NOMINAL_RE.search(cc):
            return False, "broken_case_particle"
        if not BROKEN_OKURIGANA_RE.search(cm) and BROKEN_OKURIGANA_RE.search(cc):
            return False, "broken_okurigana"
        if not DOUBLE_POTENTIAL_RE.search(cm) and DOUBLE_POTENTIAL_RE.search(cc):
            return False, "double_potential"
        if "ほぼ" in cm and not HEDGING_PRESERVE_RE.search(cc):
            return False, "qualifier_dropped"

    if len(masked) >= 12 and len(candidate) < len(masked) * 0.3:
        return False, "too_short"
    if len(candidate) > len(masked) * 2.5 + 32:
        return False, "too_long"
    if len(cm) >= 12 and char_precision(cc, cm) < 0.40:
        return False, "low_char_precision"

    return True, "ok"


def allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def query_llm(port: int, system_prompt: str, text: str, context: list[str] | None = None) -> str:
    if context:
        ctx_str = "\n".join(s.strip() for s in context if s.strip())
        user_msg = f"<context>\n{ctx_str}\n</context>\n<target>\n{text}\n</target>" if ctx_str else text
    else:
        user_msg = text

    payload = json.dumps(
        {
            "model": "local",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 160,
            "cache_prompt": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"]
    cleaned = THINK_BLOCK_RE.sub("", raw.strip()).strip()
    cleaned = CONTEXT_LEAK_RE.sub("", cleaned).strip()
    m = TARGET_WRAP_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    return cleaned


def is_json_payload(text: str) -> bool:
    s = text.strip()
    if not ((s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))):
        return False
    try:
        val = json.loads(s)
        return isinstance(val, (dict, list))
    except Exception:
        return False


def split_topic_label_prefix(body: str):
    m = TOPIC_LABEL_RE.match(body)
    if not m:
        return "", body
    raw = m.group(1)
    rest = body[len(raw) :]
    core = re.sub(r"(?::\*\*[ \t]+|:[ \t]+|：[ \t]*)\Z", "", raw).replace("**", "").strip()
    if not core or re.match(r"\Ahttps?\Z", core, re.IGNORECASE) or SENTENCE_PREDICATE_LABEL_RE.search(core):
        return "", body
    if (
        raw.count("`") % 2 != 0
        or raw.count('"') % 2 != 0
        or len(re.findall(r"\*\*", raw)) % 2 != 0
        or raw.count("(") != raw.count(")")
        or raw.count("（") != raw.count("）")
        or raw.count("[") != raw.count("]")
        or raw.count("「") != raw.count("」")
    ):
        return "", body
    return raw, rest


def run_pipeline_sim(port: int, system_prompt: str, text: str, legacy_guards: bool, context: list[str] | None = None):
    if is_json_payload(text):
        return text, text, "skipped_json"

    m = MARKDOWN_PREFIX_RE.match(text)
    md_prefix = m.group(1) if m else ""
    body = text[len(md_prefix) :]
    if not legacy_guards:
        lbl, rest = split_topic_label_prefix(body)
        if lbl:
            md_prefix = f"{md_prefix}{lbl}"
            body = rest
    if len(body.strip()) < 10:
        return text, text, "skipped_short"

    masked, phs = mask_text(body)
    cand_masked = query_llm(port, system_prompt, masked, context=context)
    raw_unmasked = f"{md_prefix}{unmask_text(cand_masked, phs)}"
    ok, reason = validate_output(cand_masked, masked, phs, legacy_guards=legacy_guards)
    final = raw_unmasked if ok else text
    return final, raw_unmasked, reason


def main():
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ljack"
    parser = argparse.ArgumentParser(description="Evaluate ljack GGUF LoRA adapter via llama-server.")
    parser.add_argument("--llama-server", type=Path, default=cache_root / "llama-server" / "llama-server")
    parser.add_argument("--model", type=Path, default=cache_root / "models" / "Qwen3-4B-Instruct-2507-Q6_K.gguf")
    parser.add_argument("--lora", type=Path, default=cache_root / "lora" / "ljack-qwen3-4b-lora.gguf")
    parser.add_argument("--no-lora", action="store_true", help="Evaluate base model without LoRA")
    parser.add_argument("--legacy-prompt", action="store_true", help="Use v0.7.6 system prompt")
    parser.add_argument("--legacy-guards", action="store_true", help="Use v0.7.6 strict multiset/negation guards")
    parser.add_argument("--out-json", type=Path, default=None, help="Save detailed JSON report")
    args = parser.parse_args()

    sys_prompt = LEGACY_SYSTEM_PROMPT if args.legacy_prompt else DEFAULT_SYSTEM_PROMPT
    port = allocate_free_port()

    cmd = [
        str(args.llama_server),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", "1024",
        "-np", "1",
        "-fa", "on",
        "--spec-type", "ngram-simple",
    ]
    if not args.no_lora and args.lora:
        cmd += ["--lora", str(args.lora)]
    cmd += ["-m", str(args.model)]

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{args.llama_server.parent}:/usr/lib/wsl/lib:{env.get('LD_LIBRARY_PATH', '')}"

    print(f"[eval] Starting llama-server on port {port} (lora={'none' if args.no_lora else args.lora})...")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    try:
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                if proc.poll() is not None:
                    print(proc.stdout.read()[-1500:], file=sys.stderr)
                    sys.exit(1)
                time.sleep(0.3)
        if not ready:
            print("[eval] Timed out waiting for llama-server", file=sys.stderr)
            sys.exit(1)

        # Warmup KV cache
        query_llm(port, sys_prompt, "これはウォームアップ用のテスト文です。")

        report = {"suites": {}, "meta": {"lora": None if args.no_lora else str(args.lora), "legacy_prompt": args.legacy_prompt, "legacy_guards": args.legacy_guards}}

        for suite_name, probes, expect_change in [
            ("holdout_rewrites", HOLDOUT_REWRITES, True),
            ("unseen_claude", UNSEEN_CLAUDE_PROBES, True),
            ("keep_probes", KEEP_PROBES, False),
        ]:
            t0 = time.time()
            changed = 0
            guard_rejected = 0
            items = []
            for src in probes:
                final, raw_llm, reason = run_pipeline_sim(port, sys_prompt, src, args.legacy_guards)
                if final != src:
                    changed += 1
                if reason != "ok" and reason != "skipped_short" and raw_llm != src:
                    guard_rejected += 1
                items.append({"src": src, "final": final, "raw_llm": raw_llm, "guard": reason})
            dt = time.time() - t0
            rate = changed / len(probes)
            report["suites"][suite_name] = {
                "total": len(probes),
                "changed": changed,
                "unchanged": len(probes) - changed,
                "change_rate": round(rate, 4),
                "guard_rejected": guard_rejected,
                "avg_ms": round(dt * 1000 / len(probes), 1),
                "items": items,
            }
            if expect_change:
                print(
                    f"[eval] {suite_name:18s}: Rewritten {changed:2d}/{len(probes):2d} ({rate:5.1%}) | "
                    f"Passthrough {len(probes)-changed:2d} | Guard-rejected {guard_rejected:2d} | {dt*1000/len(probes):.1f} ms/sent"
                )
            else:
                keep_n = len(probes) - changed
                print(
                    f"[eval] {suite_name:18s}: Kept      {keep_n:2d}/{len(probes):2d} ({keep_n/len(probes):5.1%}) | "
                    f"Touched     {changed:2d} | Guard-rejected {guard_rejected:2d} | {dt*1000/len(probes):.1f} ms/sent"
                )

        # Evaluate sequential stream with 2-sentence sliding context
        t0 = time.time()
        ctx_window = []
        stream_items = []
        for src in REALWORLD_STREAM_PROBES:
            cur_ctx = list(ctx_window) if ctx_window else None
            final, raw_llm, reason = run_pipeline_sim(port, sys_prompt, src, args.legacy_guards, context=cur_ctx)
            stream_items.append({"src": src, "context": cur_ctx, "final": final, "raw_llm": raw_llm, "guard": reason})
            if not src.strip().startswith(("{", "[", "|", "---")):
                ctx_window.append(final.strip())
                if len(ctx_window) > 2:
                    ctx_window.pop(0)
        dt = time.time() - t0
        report["suites"]["realworld_stream"] = {
            "total": len(REALWORLD_STREAM_PROBES),
            "avg_ms": round(dt * 1000 / len(REALWORLD_STREAM_PROBES), 1),
            "items": stream_items,
        }
        print(f"[eval] {'realworld_stream':18s}: Evaluated {len(REALWORLD_STREAM_PROBES)} sequential sentences w/ context | {dt*1000/len(REALWORLD_STREAM_PROBES):.1f} ms/sent")

        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[eval] Saved detailed JSON report to {args.out_json}")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
