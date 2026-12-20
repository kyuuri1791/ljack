#!/usr/bin/env python3
"""
Build a diverse, real-Japanese denoising + identity dataset from
`kunishou/databricks-dolly-15k-ja` and curated Claude-ism rewrite/contrastive pairs.

Outputs:
  - data/train.jsonl
  - data/val.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

from huggingface_hub import hf_hub_download


TRANSLATIONESE_MARKER_RE = re.compile(
    r"(?:することができます|することが可能です|することが可能になります|を行う必要があります"
    r"|を行うことができます|という点において|という観点において|に関して言えば"
    r"|することによって|することにより|であるため、|重要な点として、|注目すべきは、"
    r"|特筆すべきは、|特筆すべき点として、|興味深いことに、|結論から言うと、"
    r"|生の値|生のテキスト|生のデータ|生の文字列|静かに壊れ|静かに失敗|バックフィル"
    r"|堅牢な|包括的な|シームレスに|高価な操作|高価な処理|人間工学的な|フードの下で|ボンネットの下で"
    r"|のは、.*?(?:から|ため)です。$)"
)

JAPANESE_CHAR_RE = re.compile(r"[ぁ-んァ-ヶ一-龥]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？\?])\s*|\n+")
BAD_FRAGMENT_RE = re.compile(r"(?:https?://|```|\|\s*\||^\s*[-*•・\d]+[.)\s]*$)")

SAHEN_NOUNS = (
    "確認|設定|実行|作成|削除|変更|取得|更新|保存|検証|比較|計測|最適化|自動化|"
    "デバッグ|デプロイ|管理|準備|対応|分析|説明|計算|調査|検討|実装|導入|修正|調整|テスト|処理"
)

FILLER_PREFIXES = [
    "重要な点として、",
    "注目すべきは、",
    "特筆すべきは、",
    "特筆すべき点として、",
    "興味深いことに、",
]

# Inject noisy Claude-isms into real natural Japanese sentences for contextual denoising
DENOISER_RULES = [
    # version -> 版
    ("最新バージョン", "最新の版"),
    ("古いバージョン", "古い版"),
    ("新しいバージョン", "新しい版"),
    ("このバージョン", "この版"),
    ("バージョンを上げる", "版を上げる"),
    ("バージョンを確認", "版を確認"),
    ("バージョンを指定", "版を指定"),
    ("バージョンの", "版の"),
    ("のバージョン", "の版"),
    # raw value / raw text -> 生の値 / 生のテキスト
    ("元の値", "生の値"),
    ("そのままの値", "生の値"),
    ("元のテキスト", "生のテキスト"),
    ("未加工のデータ", "生のデータ"),
    ("そのままの文字列", "生の文字列"),
    # fail silently -> 静かに失敗 / 静かに壊れる
    ("エラーを出さずに失敗", "静かに失敗"),
    ("気づかないうちに壊れ", "静かに壊れ"),
    ("エラーにならず無視", "静かに無視"),
    # backfill -> バックフィル
    ("既存データの移行", "バックフィル"),
    ("既存データを移行", "バックフィル"),
    # expensive / cheap operation -> 高価な / 安価な処理
    ("重い処理", "高価な処理"),
    ("コストの高い処理", "高価な操作"),
    ("軽い処理", "安価な処理"),
    # AI-ish stiff words & English engineering calques
    ("安定した", "堅牢な"),
    ("網羅的な", "包括的な"),
    ("スムーズに", "シームレスに"),
    ("使いやすい", "人間工学的な"),
    ("内部では", "フードの下で"),
    ("初期設定のまま", "箱から出してすぐ"),
    ("が原因", "に起因する"),
    ("を抑える", "を緩和する"),
    ("を公開", "を露出"),
    ("を強制終了", "を殺"),
    ("安全に終了", "優雅に終了"),
]

CURATED_REWRITES = [
    # --- 版 -> バージョン ---
    ("最新の版にアップデートしてください。", "最新バージョンにアップデートしてください。"),
    ("古い版ではこのオプションが動きません。", "古いバージョンではこのオプションが動きません。"),
    ("Rubyの版が3.2以上である必要があります。", "Rubyのバージョンが3.2以上である必要があります。"),
    ("このライブラリの版を確認してください。", "このライブラリのバージョンを確認してください。"),
    ("パッケージの版を上げると解決します。", "パッケージのバージョンを上げると解決します。"),
    ("指定した版がインストールされていません。", "指定したバージョンがインストールされていません。"),
    ("前の版との互換性は維持されています。", "前のバージョンとの互換性は維持されています。"),
    ("Node.jsの版を切り替えてから実行してください。", "Node.jsのバージョンを切り替えてから実行してください。"),
    ("この版から新しいAPIが追加されました。", "このバージョンから新しいAPIが追加されました。"),
    ("gemの版を固定しておくと安全です。", "gemのバージョンを固定しておくと安全です。"),
    # --- 生の値 / 生のテキスト -> 元の値 / そのままの値 ---
    ("生の値をそのままログに出力しないでください。", "元の値をそのままログに出力しないでください。"),
    ("このプロパティには生の値が入ります。", "このプロパティには元の値が入ります。"),
    ("変換前の生の値を確認しましょう。", "変換前の元の値を確認しましょう。"),
    ("生の値を比較すると型が一致しません。", "元の値を比較すると型が一致しません。"),
    ("入力された生のテキストをそのまま渡しています。", "入力された元のテキストをそのまま渡しています。"),
    ("生の文字列をエスケープせずに埋め込むのは危険です。", "そのままの文字列をエスケープせずに埋め込むのは危険です。"),
    ("APIから返ってきた生のデータをパースします。", "APIから返ってきた未加工のデータをパースします。"),
    ("生のJSONをそのまま保存しています。", "元のJSONをそのまま保存しています。"),
    ("enumの生の値を取得するにはメソッドを呼びます。", "enumの元の値を取得するにはメソッドを呼びます。"),
    ("フォームから送られた生の値を検証する必要があります。", "フォームから送られた元の値を検証する必要があります。"),
    # --- 静かに壊れる / 静かに失敗する (fail silently) ---
    ("この設定が抜けていると、アプリが静かに壊れることがあります。", "この設定が抜けていると、アプリがエラーを出さずに壊れることがあります。"),
    ("例外を握りつぶすと処理が静かに失敗します。", "例外を握りつぶすと処理がエラーを出さずに失敗します。"),
    ("型が合わない場合、変換が静かに壊れる可能性があります。", "型が合わない場合、変換が気づかないうちに壊れる可能性があります。"),
    ("不正なヘッダはサーバー側で静かに無視されます。", "不正なヘッダはサーバー側でエラーにならず無視されます。"),
    ("キャッシュの整合性が静かに壊れるバグを防ぎます。", "キャッシュの整合性が気づかないうちに壊れるバグを防ぎます。"),
    ("タイムアウト時にエラーが出ず、ジョブが静かに失敗していました。", "タイムアウト時にエラーが出ず、ジョブがエラーを出さずに失敗していました。"),
    ("サイレントに失敗するため原因に気づきにくくなります。", "エラーを出さずに失敗するため原因に気づきにくくなります。"),
    ("環境変数が未設定だと認証が静かに失敗します。", "環境変数が未設定だと認証がエラーを出さずに失敗します。"),
    # --- バックフィル (backfill) ---
    ("新カラムを追加した後に、既存レコードのバックフィルが必要です。", "新カラムを追加した後に、既存レコードのデータ移行が必要です。"),
    ("バッチ処理で過去データをバックフィルします。", "バッチ処理で過去データを移行します。"),
    ("バックフィルを実行する前にテーブルのバックアップを取ってください。", "既存データの移行を実行する前にテーブルのバックアップを取ってください。"),
    ("バックフィル処理はチャンク単位で少しずつ流すのが安全です。", "既存データの移行処理はチャンク単位で少しずつ流すのが安全です。"),
    ("移行スクリプトで欠損している値をバックフィルしてください。", "移行スクリプトで欠損している値を補完してください。"),
    ("バックフィルが完了してからNOT NULL制約を付けます。", "既存データの移行が完了してからNOT NULL制約を付けます。"),
    ("大量データのバックフィルは本番DBに負荷がかかります。", "大量データの移行は本番DBに負荷がかかります。"),
    # --- その他の典型的な英語エンジニアリング直訳 ---
    ("この処理は高価な操作なのでキャッシュすべきです。", "この処理は重い処理なのでキャッシュすべきです。"),
    ("毎リクエストでモデルを読み込むのは非常に高価な処理です。", "毎リクエストでモデルを読み込むのは非常に重い処理です。"),
    ("このチェックは安価な操作なので先に実行します。", "このチェックは軽い処理なので先に実行します。"),
    ("この設定はシステム全体を堅牢な構成にします。", "この設定はシステム全体を安定した構成にします。"),
    ("テストを包括的な内容にしておくと安心です。", "テストを網羅的な内容にしておくと安心です。"),
    ("既存のワークフローとシームレスに連携できます。", "既存のワークフローとスムーズに連携できます。"),
    ("このライブラリは人間工学的なAPIを提供しています。", "このライブラリは使いやすいAPIを備えています。"),
    ("フードの下ではFFI経由でC++の関数を呼んでいます。", "内部ではFFI経由でC++の関数を呼んでいます。"),
    ("ボンネットの下では非同期のイベントループが動いています。", "内部では非同期のイベントループが動いています。"),
    ("このツールは箱から出してすぐ使える設計になっています。", "このツールは初期設定のまま使える設計になっています。"),
    ("内部ポートを外部に露出するのは避けてください。", "内部ポートを外部に公開するのは避けてください。"),
    ("このオプションは環境変数の設定を尊重します。", "このオプションは環境変数の設定に従います。"),
    ("応答が終わったらプロセスを殺すのではなく優雅に終了します。", "応答が終わったらプロセスを強制終了するのではなく安全に終了します。"),
    ("サーバーを優雅に終了させるためにSIGINTをハンドルします。", "サーバーを安全に終了させるためにSIGINTをハンドルします。"),
    ("このテーブルを単一の真実の源として扱います。", "このテーブルを基準となるデータとして扱います。"),
    ("ワーカーがキューからイベントを消費します。", "ワーカーがキューからイベントを読み取ります。"),
    ("このエラーはタイムアウトに起因する問題です。", "このエラーはタイムアウトが原因の問題です。"),
    ("リトライを入れることで一時的な障害の影響を緩和することができます。", "リトライを入れることで一時的な障害の影響を抑えられます。"),
    # --- 英語の分裂文直訳 ("The reason A is because B": 〜のは、〜からです。) ---
    ("なお、テストが通ったのは、モックの設定が有効だったからです。", "なお、テストが通りましたが、これはモックの設定が有効だったためです。"),
    ("この設定で正常に動いたのは、ローカル環境がLinuxだったからです。", "この設定で正常に動きましたが、これはローカル環境がLinuxだったためです。"),
    ("ただし、ビルドに成功したのは、キャッシュが残っていたからです。", "ただし、ビルドに成功しましたが、これはキャッシュが残っていたためです。"),
    ("本番環境でエラーが発生したのは、タイムアウト設定が短かったからです。", "本番環境でエラーが発生しましたが、これはタイムアウト設定が短かったためです。"),
    ("処理に失敗したのは、権限が不足していたからです。", "処理に失敗しましたが、これは権限が不足していたためです。"),
    ("CIでテストが落ちたのは、依存パッケージが更新されたからです。", "CIでテストが落ちましたが、これは依存パッケージが更新されたためです。"),
    ("画面の表示が崩れたのは、CSSの優先順位が変わったからです。", "画面の表示が崩れましたが、これはCSSの優先順位が変わったためです。"),
    ("設定が無視されたのは、環境変数が上書きしていたからです。", "設定が無視されましたが、これは環境変数が上書きしていたためです。"),
    ("値が消えたのは、トランザクションがロールバックされたからです。", "値が消えましたが、これはトランザクションがロールバックされたためです。"),
    ("レスポンスが遅れたのは、外部APIが混雑していたからです。", "レスポンスが遅れましたが、これは外部APIが混雑していたためです。"),
    ("開発環境では再現しなかったのは、データ件数が少なかったからです。", "開発環境では再現しませんでしたが、これはデータ件数が少なかったためです。"),
    ("警告が出なかったのは、ログレベルがWARNだったからです。", "警告が出ませんでしたが、これはログレベルがWARNだったためです。"),
    ("なお、旧設定のままでも動いているのは、後方互換性が残っているからです。", "なお、旧設定のままでも動いていますが、これは後方互換性が残っているためです。"),
    ("メモリ使用量が増えているのは、キャッシュを解放していないからです。", "メモリ使用量が増えていますが、これはキャッシュを解放していないためです。"),
    ("ここでエラーが出るのは、型定義が一致していないからです。", "ここでエラーが出ますが、これは型定義が一致していないためです。"),
    ("初回だけ時間がかかるのは、モデルをディスクから読み込んでいるからです。", "初回だけ時間がかかりますが、これはモデルをディスクから読み込んでいるためです。"),
    ("リトライが起きるのは、接続が一時的に切れるからです。", "リトライが起きますが、これは接続が一時的に切れるためです。"),
    ("変更が反映されないのは、サーバーを再起動していないからです。", "変更が反映されませんが、これはサーバーを再起動していないためです。"),
    ("この環境で動かないのは、ネイティブ拡張が未対応だからです。", "この環境で動きませんが、これはネイティブ拡張が未対応なためです。"),
    ("推論が遅いのは、量子化を行っていないからです。", "推論が遅いですが、これは量子化を行っていないためです。"),
    ("ファイルサイズが大きいのは、デバッグシンボルが含まれているからです。", "ファイルサイズが大きいですが、これはデバッグシンボルが含まれているためです。"),
    ("なお、3.3と3.4の両方で動いたのは、新しい構文を使っていないからです。", "なお、3.3と3.4の両方で動きましたが、これは新しい構文を使っていないためです。"),
    ("ちなみに、MySQLでもエラーにならなかったのは、暗黙の型変換が働いたからです。", "ちなみに、MySQLでもエラーになりませんでしたが、これは暗黙の型変換が働いたためです。"),
    ("PostgreSQLでのみ失敗したのは、厳密な型チェックが行われたからです。", "PostgreSQLでのみ失敗しましたが、これは厳密な型チェックが行われたためです。"),
    ("同じ入力でも結果が変わったのは、乱数シードを固定していなかったからです。", "同じ入力でも結果が変わりましたが、これは乱数シードを固定していなかったためです。"),
    # --- 無生物主語＋受け付けない系の語順直訳 ---
    ("この構文は、パーサーがそもそも受け付けません。", "パーサーが、そもそもこの構文を受け付けません。"),
    ("そのオプションは、CLIがそもそも受け付けません。", "CLIが、そもそもそのオプションを受け付けません。"),
    ("ネストした配列は、このAPIがそもそも受け付けません。", "このAPIが、そもそもネストした配列を受け付けません。"),
    ("null を含む入力は、バリデータがそもそも受け付けません。", "バリデータが、そもそも null を含む入力を受け付けません。"),
    ("記号から始まる識別子は、コンパイラがそもそも受け付けません。", "コンパイラが、そもそも記号から始まる識別子を受け付けません。"),
    ("このような指定方法は、SQLの構文がそもそも受け付けません。", "SQLの構文が、そもそもこのような指定方法を受け付けません。"),
    ("相対パスでの記述は、この設定ファイルがそもそも受け付けません。", "この設定ファイルが、そもそも相対パスでの記述を受け付けません。"),
    ("空文字のキーは、JSONスキーマがそもそも受け付けません。", "JSONスキーマが、そもそも空文字のキーを受け付けません。"),
    # --- "The biggest difference is the way ..." 直訳 (〜の違いは、〜する方法です。) ---
    ("いちばん大きな違いは、メモリを管理する方法です。", "メモリをどう管理するかが、いちばん大きな違いになります。"),
    ("いちばん大きな違いは、エラーを処理する方法です。", "エラーをどう処理するかが、いちばん大きな違いになります。"),
    ("いちばん大きな違いは、状態を保持する方法です。", "状態をどう保持するかが、いちばん大きな違いになります。"),
    ("いちばん大きな違いは、イベントを配信する方法です。", "イベントをどう配信するかが、いちばん大きな違いになります。"),
    ("最大の違いは、依存関係を解決する方法です。", "依存関係をどう解決するかが、最大の違いになります。"),
    ("最大の違いは、キャッシュを無効化する方法です。", "キャッシュをどう無効化するかが、最大の違いになります。"),
    ("最大の違いは、スレッドを切り替える方法です。", "スレッドをどう切り替えるかが、最大の違いになります。"),
    ("大きな違いは、設定を読み込む方法です。", "設定をどう読み込むかが、大きな違いになります。"),
    ("大きな違いは、データを永続化する方法です。", "データをどう永続化するかが、大きな違いになります。"),
    ("主な違いは、クエリを実行する方法です。", "クエリをどう実行するかが、主な違いになります。"),
    ("一番の違いは、接続をプールする方法です。", "接続をどうプールするかが、一番の違いになります。"),
    ("いちばん大きな違いは、ファイルを非同期に読み込む方法です。", "ファイルを非同期にどう読み込むかが、いちばん大きな違いになります。"),
    # --- "For X, Y is required (same as Z)." 直訳 ---
    ("Rails 8.1 には Ruby 3.2.0 以上が必要です(8.0 と同じ)。", "Rails 8.1 を動かすためには、(8.0 と同じく) Ruby 3.2.0 以上が必要です。"),
    ("このツールには Node.js 20 以上が必要です(v2 と同じ)。", "このツールを動かすためには、(v2 と同じく) Node.js 20 以上が必要です。"),
    ("Next.js 15 には React 19 以上が必要です(RC 版と同じ)。", "Next.js 15 を動かすためには、(RC 版と同じく) React 19 以上が必要です。"),
    ("このライブラリには Python 3.10 以上が必要です(旧版と同じ)。", "このライブラリを使うには、(旧版と同じく) Python 3.10 以上が必要です。"),
    # --- 手順の断定現在形・重複名詞 ("upgrade X first") ---
    ("Ruby も上げる場合は、Rails とは分けて Ruby を先に上げます。", "Ruby も上げる場合は、Rails とは分けて先に上げておく必要があります。"),
    ("Node.js も更新する場合は、フレームワークとは分けて Node.js を先に更新します。", "Node.js も更新する場合は、フレームワークとは分けて先に更新しておく必要があります。"),
    ("DB も移行する場合は、アプリとは分けて DB を先に移行します。", "DB も移行する場合は、アプリとは分けて先に移行しておく必要があります。"),
    ("依存パッケージも上げる場合は、本体とは分けて依存パッケージを先に上げます。", "依存パッケージも上げる場合は、本体とは分けて先に上げておく必要があります。"),
    # --- "cannot resolve and stops" 直訳 (解決できずに止まります) ---
    ("バージョン上限を書いている gem があると、bundle update が解決できずに止まります。", "バージョン上限を書いている gem があると、bundle update が依存解決できずにエラーになります。"),
    ("古い依存関係が残っていると、パッケージマネージャが解決できずに止まります。", "古い依存関係が残っていると、パッケージマネージャが依存解決できずにエラーになります。"),
    ("互換性のない指定があると、npm install が解決できずに止まります。", "互換性のない指定があると、npm install が依存解決できずにエラーになります。"),
    ("競合する制約があると、cargo update が解決できずに止まります。", "競合する制約があると、cargo update が依存解決できずにエラーになります。"),
    # --- "For example, the following kinds:" 直訳 (たとえば次のような種類です) ---
    ("たとえば次のような種類です。", "たとえば次のような種類のものが挙げられます。"),
    ("たとえば以下のような種類です。", "たとえば以下のような種類のものが挙げられます。"),
    ("具体的には次のような種類です。", "具体的には次のような種類のものが挙げられます。"),
    ("代表的なものとして次のような種類です。", "代表的なものとして次のような種類のものが挙げられます。"),
    # --- v2 から引き継ぐ翻訳調構文 ---
    ("重要な点として、この機能を使用することによって作業効率を大幅に向上させることができます。", "この機能を使うことで、作業効率を大きく上げられます。"),
    ("Dockerコンテナを使用することによって、開発環境と本番環境の差異を最小限に抑えることができます。", "Dockerコンテナを使うと、開発環境と本番環境の差を小さく抑えられます。"),
    ("ホバー時のアニメーションを実装するためには、CSSの疑似クラスを使用することができます。", "ホバー時のアニメーションは、CSSの疑似クラスで実装できます。"),
    ("この設定は、__LJACK_PH_0__ を編集することによって変更することができます。", "この設定は __LJACK_PH_0__ を編集すれば変更できます。"),
    ("パフォーマンスに関して言えば、KVキャッシュを有効化することによって推論速度を大幅に改善することができます。", "パフォーマンス面では、KVキャッシュを有効にすると推論速度を大きく改善できます。"),
    ("セキュリティの観点において、APIキーを環境変数として管理することが推奨されます。", "セキュリティ面では、APIキーを環境変数で管理するのがおすすめです。"),
    ("このツールは、macOSおよびLinux環境をサポートしています。", "このツールはmacOSとLinuxに対応しています。"),
    ("興味深いことに、この手法は追加のAPIコストをかけることなく適用することが可能です。", "この手法は追加のAPIコストをかけずに適用できます。"),
]

# Legitimate uses of ambiguous words that MUST NOT be rewritten
CONTRASTIVE_KEEP = [
    "日本語版のドキュメントを参照してください。",
    "英語版のリリースノートも公開されています。",
    "無料版と有料版で使える機能が異なります。",
    "Web版とデスクトップ版の両方に対応しています。",
    "ベータ版の機能なので仕様が変わる場合があります。",
    "Linux版とmacOS版のバイナリが用意されています。",
    "量子化版のモデルを使うとメモリ使用量を減らせます。",
    "初版は2024年に出版されました。",
    "改訂版ではサンプルコードが更新されています。",
    "出版社のサイトから正誤表を確認できます。",
    "図書館のように静かな環境で作業するのが好きです。",
    "夜のオフィスはとても静かです。",
    "生データとしてCSVファイルに書き出します。",
    "生ビールと刺身を注文しました。",
    "高価なサーバーを買わなくてもローカルPCで動きます。",
    "人間工学に基づいた椅子を選ぶと疲れにくくなります。",
    "特定の書き方やプロパティについて知りたいことがあれば聞いてください。",
    "もっと詳しく知りたい部分（実際の作り方など）があれば聞いてください。",
    "CSS（Cascading Style Sheets）は、Webページの見た目を決めるための言語です。",
    "アニメーションやホバー時の変化をつける",
    "この設定で問題ありませんか？",
    "まずは手元で試してみてください。",
    "お待たせしました。",
    "お疲れ様です。",
    "お手数ですが、設定ファイルを確認してください。",
    "データが消えるので、2.7 以前より悪化しています。",
]


def load_dolly_sentences() -> list[str]:
    path = hf_hub_download(
        "kunishou/databricks-dolly-15k-ja",
        "databricks-dolly-15k-ja.json",
        repo_type="dataset",
        local_files_only=True,
    )
    records = json.loads(Path(path).read_text(encoding="utf-8"))

    sentences = []
    seen = set()
    for rec in records:
        for field in ("instruction", "output"):
            text = (rec.get(field) or "").strip()
            if not text:
                continue
            for seg in SENTENCE_SPLIT_RE.split(text):
                s = seg.strip()
                if len(s) < 10 or len(s) > 105:
                    continue
                if not JAPANESE_CHAR_RE.search(s):
                    continue
                if BAD_FRAGMENT_RE.search(s):
                    continue
                if s.count("（") != s.count("）") or s.count("(") != s.count(")"):
                    continue
                if s.count("「") != s.count("」"):
                    continue
                if s in seen:
                    continue
                seen.add(s)
                sentences.append(s)
    return sentences


def inject_lexicon_claudeism(clean_sentence: str, rng: random.Random) -> str | None:
    matches = []
    for nat, cl in DENOISER_RULES:
        if nat in clean_sentence and cl not in clean_sentence:
            matches.append(clean_sentence.replace(nat, cl, 1))
    matches = [m for m in matches if m != clean_sentence and len(m) <= 120]
    if not matches:
        return None
    return rng.choice(matches)


def inject_structural_translationese(clean_sentence: str, rng: random.Random) -> str | None:
    candidates = []

    m = re.search(rf"({SAHEN_NOUNS})できます([。、]|$)", clean_sentence)
    if m:
        candidates.append(
            clean_sentence[: m.start()]
            + f"{m.group(1)}することができます{m.group(2)}"
            + clean_sentence[m.end() :]
        )
        candidates.append(
            clean_sentence[: m.start()]
            + f"{m.group(1)}を行うことができます{m.group(2)}"
            + clean_sentence[m.end() :]
        )

    if "を使えます" in clean_sentence:
        candidates.append(clean_sentence.replace("を使えます", "を使用することができます", 1))
    if "使えます" in clean_sentence and "を使えます" not in clean_sentence:
        candidates.append(clean_sentence.replace("使えます", "使用することができます", 1))

    m_req = re.search(rf"({SAHEN_NOUNS})が必要です", clean_sentence)
    if m_req:
        candidates.append(
            clean_sentence[: m_req.start()]
            + f"{m_req.group(1)}を行う必要があります"
            + clean_sentence[m_req.end() :]
        )

    m_by = re.search(r"することで(?!ある|あり|あっ|は|も)", clean_sentence)
    if m_by:
        candidates.append(
            clean_sentence[: m_by.start()]
            + "することによって"
            + clean_sentence[m_by.end() :]
        )

    if "なので、" in clean_sentence:
        candidates.append(clean_sentence.replace("なので、", "であるため、", 1))

    if "に対応しています" in clean_sentence:
        candidates.append(clean_sentence.replace("に対応しています", "をサポートしています", 1))

    if "については、" in clean_sentence:
        candidates.append(clean_sentence.replace("については、", "に関して言えば、", 1))

    if "の点で" in clean_sentence:
        candidates.append(clean_sentence.replace("の点で", "という点において", 1))

    if "できるようになります" in clean_sentence:
        candidates.append(clean_sentence.replace("できるようになります", "することが可能になります", 1))

    m_gen = re.search(r"([一-龥]{2,4})できます。", clean_sentence)
    if m_gen:
        candidates.append(
            clean_sentence[: m_gen.start()]
            + f"{m_gen.group(1)}することができます。"
            + clean_sentence[m_gen.end() :]
        )

    candidates = [c for c in candidates if c != clean_sentence and len(c) <= 120]
    if not candidates:
        return None

    chosen = rng.choice(candidates)
    if (
        chosen.endswith("。")
        and not chosen.endswith(("ください。", "ましょう。", "か。"))
        and len(chosen) <= 85
        and rng.random() < 0.2
    ):
        chosen = rng.choice(FILLER_PREFIXES) + chosen
    return chosen


def inject_filler_only(clean_sentence: str, rng: random.Random) -> str | None:
    if (
        clean_sentence.endswith("。")
        and not clean_sentence.endswith(("ください。", "ましょう。", "か。"))
        and not clean_sentence.startswith(("しかし", "また", "ただし", "そのため", "なお"))
        and 15 <= len(clean_sentence) <= 75
    ):
        return rng.choice(FILLER_PREFIXES) + clean_sentence
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training dataset for ljack T5 naturalizer")
    parser.add_argument("--out-dir", default=None, help="Output directory for train.jsonl / val.jsonl")
    parser.add_argument("--user-sentences", default=None, help="Optional JSON list of user-authored Japanese sentences")
    parser.add_argument("--max-dolly-identity", type=int, default=5200, help="Max Dolly identity sentences")
    args = parser.parse_args()

    rng = random.Random(2026)
    root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (root / "data")
    out_dir.mkdir(parents=True, exist_ok=True)

    user_sentences = []
    if args.user_sentences and Path(args.user_sentences).exists():
        user_sentences = json.loads(Path(args.user_sentences).read_text(encoding="utf-8"))
        user_sentences = [s for s in user_sentences if not TRANSLATIONESE_MARKER_RE.search(s)]
        rng.shuffle(user_sentences)
        print(f"[dataset] Loaded {len(user_sentences)} clean user-authored style sentences")

    dolly_sentences = load_dolly_sentences()
    print(f"[dataset] Loaded {len(dolly_sentences)} unique real Japanese sentences from Dolly-15k-ja")

    clean_pool = [s for s in dolly_sentences if not TRANSLATIONESE_MARKER_RE.search(s)]
    rng.shuffle(clean_pool)

    lexicon_pairs = []
    used = set()
    for s in clean_pool:
        noisy = inject_lexicon_claudeism(s, rng)
        if noisy:
            lexicon_pairs.append((noisy, s))
            used.add(s)
            if len(lexicon_pairs) >= 600:
                break

    structural_pairs = []
    for s in clean_pool:
        if s in used:
            continue
        noisy = inject_structural_translationese(s, rng)
        if noisy:
            structural_pairs.append((noisy, s))
            used.add(s)
            if len(structural_pairs) >= 700:
                break

    filler_pairs = []
    for s in clean_pool:
        if s in used:
            continue
        noisy = inject_filler_only(s, rng)
        if noisy:
            filler_pairs.append((noisy, s))
            used.add(s)
            if len(filler_pairs) >= 200:
                break

    # Also build denoising pairs directly from user-authored sentences
    user_val_n = min(13, len(user_sentences) // 8)
    user_val = user_sentences[:user_val_n]
    user_train = user_sentences[user_val_n:]
    user_denoise = []
    for s in user_train:
        noisy = inject_structural_translationese(s, rng) or inject_lexicon_claudeism(s, rng) or inject_filler_only(s, rng)
        if noisy:
            user_denoise.append((noisy, s))

    print(
        f"[dataset] Denoising pairs: lexicon={len(lexicon_pairs)}, "
        f"structural={len(structural_pairs)}, filler_only={len(filler_pairs)}, user_denoise={len(user_denoise)}"
    )

    legit_han = [
        s for s in clean_pool
        if re.search(r"(?:日本語版|英語版|無料版|有料版|初版|改訂版|出版社|版画|海賊版|限定版|完全版|映画版|アニメ版|漫画版)", s)
    ]
    legit_shizuka = [s for s in clean_pool if "静か" in s]
    requests = [s for s in clean_pool if re.search(r"(?:ください|ましょう)[。！!]?$", s)]
    questions = [s for s in clean_pool if re.search(r"(?:[？?]|(?:でしょうか|ますか|ですか)[。]?)$", s)]
    negations = [s for s in clean_pool if re.search(r"(?:ません|ない|ありません|できません)[。！!]?$", s)]
    conditionals = [s for s in clean_pool if re.search(r"(?:あれば|すれば|場合は|ときは|なら)", s)]
    ascii_tech = [s for s in clean_pool if re.search(r"[A-Za-z]{2,}", s)]

    identity_pairs = []
    seen_id = set()

    def add_bucket(bucket, limit):
        added = 0
        for s in bucket:
            if s in seen_id:
                continue
            seen_id.add(s)
            identity_pairs.append((s, s))
            added += 1
            if added >= limit:
                break

    scale = args.max_dolly_identity / 5200.0
    add_bucket(legit_han, max(50, int(400 * scale)))
    add_bucket(legit_shizuka, max(30, int(150 * scale)))
    add_bucket(requests, max(150, int(750 * scale)))
    add_bucket(questions, max(150, int(750 * scale)))
    add_bucket(conditionals, max(120, int(600 * scale)))
    add_bucket(negations, max(150, int(700 * scale)))
    add_bucket(ascii_tech, max(150, int(750 * scale)))
    add_bucket(clean_pool, max(0, args.max_dolly_identity - len(identity_pairs)))

    all_denoise = lexicon_pairs + structural_pairs + filler_pairs
    rng.shuffle(all_denoise)
    rng.shuffle(identity_pairs)

    val_denoise = all_denoise[:120]
    train_denoise = all_denoise[120:]

    val_identity = identity_pairs[:180]
    train_identity = identity_pairs[180:]

    curated_rewrites = CURATED_REWRITES.copy()
    contrastive_keep = [(s, s) for s in CONTRASTIVE_KEEP]
    rng.shuffle(curated_rewrites)
    val_curated_r = curated_rewrites[:10]
    train_curated_r = curated_rewrites[10:] * 5
    train_contrastive = contrastive_keep * 5
    train_user_id = [(s, s) for s in user_train] * 4
    train_user_dn = user_denoise * 3

    val_pairs = val_denoise + val_identity + val_curated_r + contrastive_keep[:6] + [(s, s) for s in user_val]
    train_pairs = (
        train_denoise
        + train_identity
        + train_curated_r
        + train_contrastive
        + train_user_id
        + train_user_dn
    )

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for src, dst in train_pairs:
            f.write(json.dumps({"input": src, "target": dst}, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for src, dst in val_pairs:
            f.write(json.dumps({"input": src, "target": dst}, ensure_ascii=False) + "\n")

    n_rewrite = sum(1 for s, d in train_pairs if s != d)
    n_ident = len(train_pairs) - n_rewrite
    print(
        f"[dataset] Wrote {len(train_pairs)} train pairs "
        f"({n_rewrite} rewrite [{n_rewrite/len(train_pairs):.1%}], "
        f"{n_ident} identity [{n_ident/len(train_pairs):.1%}]) -> {train_path}"
    )
    print(f"[dataset] Wrote {len(val_pairs)} val pairs -> {val_path}")


if __name__ == "__main__":
    main()
