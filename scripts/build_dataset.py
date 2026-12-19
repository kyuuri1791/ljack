#!/usr/bin/env python3
"""
Generate a synthetic + hand-curated dataset for fine-tuning a Japanese T5 model
to naturalize Claude-style technical Japanese while strictly preserving:
  - IT/programming terms (HTML, CSS, JavaScript, Ruby, Ractor, ONNX, Docker, etc.)
  - Katakana tech vocabulary (ホバー, スマホ対応, レスポンシブデザイン, プロキシ, etc.)
  - Markdown structure (headings, bullet labels, parentheses)
  - Placeholder tokens (__LJACK_PH_0__, __LJACK_PH_1__, ...)
  - Already-natural Japanese sentences (identity preservation ~45%)

Outputs:
  - data/train.jsonl
  - data/val.jsonl
"""

import json
import random
from pathlib import Path


# Hand-crafted high-value pairs covering real Claude Code responses
CURATED_REWRITE_PAIRS = [
    (
        "重要な点として、この機能を使用することによって作業効率を大幅に向上させることができます。",
        "この機能を使うことで、作業効率を大きく上げられます。",
    ),
    (
        "本システムにおいては、設定ファイルを編集することにより挙動を柔軟に変更することが可能となっています。",
        "このシステムでは、設定ファイルを編集して挙動を柔軟に変えられます。",
    ),
    (
        "CSSを使用することで、Webページの見た目を柔軟にカスタマイズすることができます。",
        "CSSを使うと、Webページの見た目を柔軟にカスタマイズできます。",
    ),
    (
        "注目すべきは、Ractorを活用することによってマルチコアでの並列実行が可能になるという点です。",
        "Ractorを使うと、マルチコアで並列実行できるようになります。",
    ),
    (
        "特筆すべき点として、ONNX RuntimeはCPU環境においても高速な推論を実行することができます。",
        "ONNX RuntimeはCPU環境でも高速に推論できます。",
    ),
    (
        "この問題に対処するためには、まずログファイルを確認する必要があります。",
        "この問題を解決するには、まずログファイルを確認する必要があります。",
    ),
    (
        "このエラーは、ネットワーク接続の不安定さによって引き起こされる可能性があります。",
        "このエラーは、ネットワーク接続が不安定なせいで起きることがあります。",
    ),
    (
        "セキュリティの観点において、APIキーを環境変数として管理することが推奨されます。",
        "セキュリティ面では、APIキーを環境変数で管理するのがおすすめです。",
    ),
    (
        "パフォーマンスに関して言えば、KVキャッシュを有効化することによって推論速度を大幅に改善することができます。",
        "パフォーマンス面では、KVキャッシュを有効にすると推論速度を大きく改善できます。",
    ),
    (
        "さらに、非同期I/Oを利用することにより、複数のSSEストリームを同時に処理することが可能になります。",
        "非同期I/Oを使えば、複数のSSEストリームを同時に処理できるようになります。",
    ),
    (
        "また、テストスイートを定期的に実行することが重要です。",
        "テストスイートを定期的に回しておくと安心です。",
    ),
    (
        "結論から言うと、ルールベースとONNXモデルを組み合わせることが最も効果的です。",
        "結論として、ルールベースとONNXモデルの組み合わせが一番効果的です。",
    ),
    (
        "このライブラリは、シンプルなAPIを提供しています。",
        "このライブラリはシンプルなAPIを備えています。",
    ),
    (
        "このツールは、macOSおよびLinux環境をサポートしています。",
        "このツールはmacOSとLinuxに対応しています。",
    ),
    (
        "デバッグを容易にするために、詳細なログ出力を行う必要があります。",
        "デバッグしやすくするため、詳細なログ出力が必要です。",
    ),
    (
        "データベースのマイグレーションを実行する前に、バックアップの作成を行うことが推奨されます。",
        "データベースのマイグレーション前に、バックアップを取っておくのがおすすめです。",
    ),
    (
        "Dockerコンテナを使用することによって、開発環境と本番環境の差異を最小限に抑えることができます。",
        "Dockerコンテナを使うと、開発環境と本番環境の差を小さく抑えられます。",
    ),
    (
        "Gitのブランチ機能を活用することにより、複数の機能を並行して開発することが可能になります。",
        "Gitのブランチを使えば、複数の機能を並行して開発できるようになります。",
    ),
    (
        "TypeScriptを導入するという点において、静的型チェックによるバグの早期発見という利点があります。",
        "TypeScriptを入れると、静的型チェックでバグを早く見つけられるメリットがあります。",
    ),
    (
        "PostgreSQLのインデックスを適切に設計することによって、クエリの実行時間を劇的に短縮することができます。",
        "PostgreSQLのインデックスを適切に設計すると、クエリの実行時間を大きく縮められます。",
    ),
    (
        "キャッシュの無効化を適切に行う必要があるため、TTLの設定を慎重に検討する必要があります。",
        "キャッシュを適切に無効化するため、TTLの設定は慎重に決める必要があります。",
    ),
    (
        "ここで重要なのは、コードブロック内のテキストを変換対象から除外するということです。",
        "コードブロック内のテキストは変換対象から外すのが大切です。",
    ),
    (
        "プロキシサーバーは、クライアントとAPIサーバーの中継役として機能します。",
        "プロキシサーバーは、クライアントとAPIサーバーの中継役として動きます。",
    ),
    (
        "この設定は、__LJACK_PH_0__ を編集することによって変更することができます。",
        "この設定は __LJACK_PH_0__ を編集すれば変更できます。",
    ),
    (
        "重要な点として、__LJACK_PH_0__ を実行する前に __LJACK_PH_1__ の確認を行う必要があります。",
        "__LJACK_PH_0__ を実行する前に __LJACK_PH_1__ を確認する必要があります。",
    ),
    (
        "ホバー時のアニメーションを実装するためには、CSSの疑似クラスを使用することができます。",
        "ホバー時のアニメーションは、CSSの疑似クラスで実装できます。",
    ),
    (
        "レスポンシブデザインを採用することによって、スマホ対応を効率的に行うことができます。",
        "レスポンシブデザインを取り入れると、スマホ対応を効率よく進められます。",
    ),
    (
        "flexboxやgridを利用することで、複雑なレイアウトを簡潔に記述することが可能です。",
        "flexboxやgridを使えば、複雑なレイアウトを簡潔に書けます。",
    ),
    (
        "HTMLとCSSとJavaScriptの役割の違いを理解することが重要です。",
        "HTML・CSS・JavaScriptの役割の違いを押さえておくと役立ちます。",
    ),
    (
        "以下に具体的な実装例を示します。",
        "具体的な実装例は次の通りです。",
    ),
    (
        "さらなる詳細が必要な場合は、公式ドキュメントを参照することができます。",
        "もっと詳しく知りたい場合は、公式ドキュメントを参照できます。",
    ),
    (
        "メモリ使用量を削減するという観点において、INT8量子化を適用することが有効です。",
        "メモリ使用量を減らすには、INT8量子化が有効です。",
    ),
    (
        "この挙動は、RubyのGVLの仕様に依存しています。",
        "この挙動はRubyのGVLの仕様に依存します。",
    ),
    (
        "APIのレート制限を回避するためには、リトライ間隔を適切に設定することが推奨されます。",
        "APIのレート制限を避けるには、リトライ間隔を適切に設定するのがおすすめです。",
    ),
    (
        "認証ヘッダをそのまま転送することによって、既存の認証フローを維持することができます。",
        "認証ヘッダをそのまま転送すれば、既存の認証フローを維持できます。",
    ),
    (
        "興味深いことに、この手法は追加のAPIコストをかけることなく適用することが可能です。",
        "この手法は追加のAPIコストをかけずに適用できます。",
    ),
]

# Already natural technical Japanese sentences that MUST be preserved verbatim
CURATED_IDENTITY_SENTENCES = [
    "CSS（Cascading Style Sheets）は、Webページの見た目を決めるための言語です。",
    "CSS（Cascading Style Sheets）は、Webページの見た目を指定する言語です。",
    "## 役割の違い",
    "## 書き方の例",
    "## 基本的な使い方",
    "## 名前の「Cascading」の意味",
    "## 特にできること",
    "## よくある注意点",
    "### まとめ",
    "### セットアップ手順",
    "- HTML：ページの中身と構造を書く（見出し、文章、画像、ボタンなど）",
    "- CSS：その見た目をどう見せるかを書く（色、文字の大きさ、配置、背景、アニメーションなど）",
    "- JavaScript：動きや処理を書く（クリックしたときの反応など）",
    "- セレクタ：どの要素に当てるか（h1、.クラス名、#ID名 など）",
    "- プロパティ：何を変えるか（color、margin、padding など）",
    "- 値：どう変えるか（red、10px、center など）",
    "- 色やフォント、文字サイズを変える",
    "- レイアウトを組む（flexbox や grid で横並び・格子状に配置するなど）",
    "- 画面の大きさに合わせて見た目を変える（スマホ対応＝「レスポンシブデザイン」と呼びます）",
    "- アニメーションやホバー時の変化をつける",
    "家にたとえると、HTMLは骨組みや間取り、CSSは壁紙や色です。",
    "「どの要素に（セレクタ）」「何を（プロパティ）」「どうする（値）」という形で書きます。",
    "「段階的に流れ落ちる」という意味で、同じ要素に複数のルールが当たったときに、どれを優先するかを決める仕組みを指します。",
    "たとえば、より細かく指定したルールや、後に書いたルールが優先されます。",
    "もっと詳しく知りたい部分（実際の作り方など）があれば聞いてください。",
    "この CSS を当てると、見出し「こんにちは」が赤い大きな文字で中央に表示されます。",
    "__LJACK_PH_0__ を実行すると、ローカルプロキシが起動します。",
    "設定は __LJACK_PH_0__ と __LJACK_PH_1__ の2か所で管理します。",
    "Ractor::Port を使うと、スレッド間や Ractor 間で安全にメッセージを受け渡せます。",
    "Async::HTTP はノンブロッキング I/O で大量の接続を同時にさばけます。",
    "ONNX Runtime は学習済みモデルを CPU で高速に推論するランタイムです。",
    "まずは最小構成で動かしてから、必要に応じて機能を追加しましょう。",
    "はい、その認識で合っています。",
    "エラーの原因は、ポート番号がすでに別のプロセスで使われていたためです。",
    "修正が終わったら、テストをもう一度回して確認します。",
    "Docker イメージのビルドは数秒で終わります。",
    "Git のコミット履歴をきれいに保つと、後から原因を追いやすくなります。",
    "TypeScript を使うと、エディタ上で型の補完が効くので開発しやすくなります。",
    "PostgreSQL の EXPLAIN ANALYZE で遅いクエリの原因を調べられます。",
    "SSE（Server-Sent Events）は、サーバーからクライアントへ一方向にイベントを流し続ける仕組みです。",
]


# Compositional templates for large, diverse training coverage
TECH_SUBJECTS = [
    ("CSS", "Webページの見た目"),
    ("HTML", "ページの構造"),
    ("JavaScript", "画面の動き"),
    ("TypeScript", "型安全なフロントエンドコード"),
    ("Ruby", "スクリプトやWebアプリ"),
    ("Rails", "Webアプリケーション"),
    ("Ractor", "CPU並列処理"),
    ("Async", "非同期のHTTP通信"),
    ("ONNX Runtime", "ローカルでの推論処理"),
    ("Docker", "開発環境のコンテナ"),
    ("Git", "ソースコードの変更履歴"),
    ("PostgreSQL", "リレーショナルデータ"),
    ("Redis", "一時的なキャッシュデータ"),
    ("React", "UIコンポーネント"),
    ("Next.js", "Webサイトのページ"),
    ("Linux", "サーバープロセス"),
    ("CLIツール", "定型作業"),
    ("リバースプロキシ", "APIリクエスト"),
    ("SSEストリーム", "リアルタイムの応答"),
    ("テストコード", "リグレッション"),
    ("リンター", "コードスタイル"),
    ("バンドラ", "フロントエンドのビルド"),
    ("KVキャッシュ", "デコード時の計算"),
    ("トークナイザ", "テキストの分割"),
    ("HTTP/2", "複数リクエストの多重化"),
]

TECH_ACTIONS = [
    ("設定", "設定を", "設定"),
    ("確認", "確認を", "確認"),
    ("実行", "実行を", "実行"),
    ("作成", "作成を", "作成"),
    ("削除", "削除を", "削除"),
    ("変更", "変更を", "変更"),
    ("取得", "取得を", "取得"),
    ("更新", "更新を", "更新"),
    ("保存", "保存を", "保存"),
    ("検証", "検証を", "検証"),
    ("比較", "比較を", "比較"),
    ("計測", "計測を", "計測"),
    ("最適化", "最適化を", "最適化"),
    ("自動化", "自動化を", "自動化"),
    ("デバッグ", "デバッグを", "デバッグ"),
    ("デプロイ", "デプロイを", "デプロイ"),
]

TECH_OBJECTS = [
    "設定ファイル",
    "環境変数",
    "プロキシサーバー",
    "コンテナイメージ",
    "テストスイート",
    "データベース",
    "APIレスポンス",
    "ログ出力",
    "キャッシュ",
    "モデルファイル",
    "トークン列",
    "レイアウト",
    "アニメーション",
    "レスポンシブデザイン",
    "ホバー時のスタイル",
    "スマホ対応の画面",
    "ヘッダ情報",
    "JSONデータ",
    "Markdownファイル",
    "パッケージ依存関係",
    "__LJACK_PH_0__",
]

FILLERS = [
    "重要な点として、",
    "注目すべきは、",
    "特筆すべきは、",
    "特筆すべき点として、",
    "興味深いことに、",
    "ここで覚えておくべき点として、",
    "",
    "",
    "",
]

MODIFIERS = [
    ("簡単に", "手軽に"),
    ("柔軟に", "柔軟に"),
    ("高速に", "高速に"),
    ("安全に", "安全に"),
    ("効率的に", "効率よく"),
    ("自動で", "自動で"),
    ("そのまま", "そのまま"),
    ("安定して", "安定して"),
]


def generate_compositional_pairs(rng: random.Random, num_rewrites: int, num_identities: int):
    rewrites = []
    identities = []

    # 1. Generate translationese -> natural pairs
    for _ in range(num_rewrites):
        tech, domain = rng.choice(TECH_SUBJECTS)
        act_noun, _, act_verb = rng.choice(TECH_ACTIONS)
        obj = rng.choice(TECH_OBJECTS)
        filler = rng.choice(FILLERS)
        mod_src, mod_dst = rng.choice(MODIFIERS)

        pattern = rng.randrange(14)

        if pattern == 0:
            src = f"{filler}{tech}を使用することによって、{obj}を{mod_src}{act_verb}することができます。"
            dst = f"{tech}を使うことで、{obj}を{mod_dst}{act_verb}できます。"
        elif pattern == 1:
            src = f"{filler}{tech}を利用することで、{domain}の{act_noun}を行うことができます。"
            dst = f"{tech}を使うと、{domain}を{act_verb}できます。"
        elif pattern == 2:
            src = f"{filler}{obj}の{act_noun}を行う必要があります。"
            dst = f"{obj}を{act_verb}する必要があります。"
        elif pattern == 3:
            src = f"{filler}この機能を使用することができます。"
            dst = "この機能を使えます。"
        elif pattern == 4:
            src = f"{filler}{tech}という点において、{obj}を{mod_src}扱えるという利点があります。"
            dst = f"{tech}の点では、{obj}を{mod_dst}扱えるメリットがあります。"
        elif pattern == 5:
            src = f"{obj}に関して言えば、{tech}を使って{act_noun}を行うことが推奨されます。"
            dst = f"{obj}については、{tech}で{act_verb}するのがおすすめです。"
        elif pattern == 6:
            src = f"{tech}を導入することにより、{domain}を{mod_src}管理することが可能になります。"
            dst = f"{tech}を導入すると、{domain}を{mod_dst}管理できるようになります。"
        elif pattern == 7:
            src = f"{obj}が不足しているため、{act_noun}に失敗することが可能です。" if False else f"{obj}の設定が誤っているため、エラーが発生する可能性があります。"
            dst = f"{obj}の設定が誤っているので、エラーが起きることがあります。"
        elif pattern == 8:
            src = f"{filler}{tech}は、{domain}を管理するための機能を提供しています。"
            dst = f"{tech}には、{domain}を管理する機能があります。"
        elif pattern == 9:
            src = f"{tech}は、{obj}の自動処理をサポートしています。"
            dst = f"{tech}は{obj}の自動処理に対応しています。"
        elif pattern == 10:
            src = f"この問題は、{obj}の不整合によって引き起こされる可能性があります。"
            dst = f"この問題は{obj}の不整合が原因で起きることがあります。"
        elif pattern == 11:
            src = f"{filler}{tech}において重要なのは、{obj}を適切に{act_verb}することです。"
            dst = f"{tech}では、{obj}を適切に{act_verb}するのが大切です。"
        elif pattern == 12:
            src = f"{obj}を{act_verb}するためには、__LJACK_PH_0__ を使用することができます。"
            dst = f"{obj}を{act_verb}するには、__LJACK_PH_0__ を使えます。"
        else:
            src = f"{filler}{tech}の動作は、{obj}の状態に依存しています。"
            dst = f"{tech}の動作は{obj}の状態に依存します。"

        rewrites.append((src, dst))

    # 2. Generate identity preservation pairs (natural sentences, headings, bullets, placeholders)
    for _ in range(num_identities):
        tech, domain = rng.choice(TECH_SUBJECTS)
        act_noun, _, act_verb = rng.choice(TECH_ACTIONS)
        obj = rng.choice(TECH_OBJECTS)
        _, mod_dst = rng.choice(MODIFIERS)

        pattern = rng.randrange(12)

        if pattern == 0:
            s = f"{tech}を使うと、{obj}を{mod_dst}{act_verb}できます。"
        elif pattern == 1:
            s = f"{tech}は{domain}を扱うための仕組みです。"
        elif pattern == 2:
            s = f"## {tech}の{act_noun}方法"
        elif pattern == 3:
            s = f"### {obj}のポイント"
        elif pattern == 4:
            s = f"- {tech}：{domain}を担当する（{obj}の{act_noun}など）"
        elif pattern == 5:
            s = f"- {obj}を{mod_dst}{act_verb}する"
        elif pattern == 6:
            s = f"{obj}を確認してから、{tech}を起動してください。"
        elif pattern == 7:
            s = f"まず __LJACK_PH_0__ で{obj}を{act_verb}します。"
        elif pattern == 8:
            s = f"__LJACK_PH_0__ と __LJACK_PH_1__ を組み合わせると便利です。"
        elif pattern == 9:
            s = f"{tech}では、{obj}が優先されます。"
        elif pattern == 10:
            s = f"たとえば、{tech}で{obj}を{act_verb}する場面で役立ちます。"
        else:
            s = f"{domain}について詳しく知りたい点があれば教えてください。"

        identities.append((s, s))

    return rewrites, identities


def main() -> None:
    rng = random.Random(42)
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_rewrites, comp_identities = generate_compositional_pairs(
        rng, num_rewrites=1800, num_identities=1400
    )

    # Deduplicate compositional pairs
    comp_rewrites = list(dict.fromkeys(comp_rewrites))
    comp_identities = list(dict.fromkeys(comp_identities))

    rng.shuffle(comp_rewrites)
    rng.shuffle(comp_identities)

    # Hold out 8% of compositional pairs + dedicated curated validation cases
    val_r_n = max(40, int(len(comp_rewrites) * 0.08))
    val_i_n = max(40, int(len(comp_identities) * 0.08))

    val_pairs = comp_rewrites[:val_r_n] + comp_identities[:val_i_n]
    train_pairs = comp_rewrites[val_r_n:] + comp_identities[val_i_n:]

    # Upsample hand-curated high-quality pairs (x4) in training, keep a few in val
    curated_r = CURATED_REWRITE_PAIRS.copy()
    curated_i = [(s, s) for s in CURATED_IDENTITY_SENTENCES]

    val_pairs.extend(curated_r[:6])
    val_pairs.extend(curated_i[:8])
    train_pairs.extend(curated_r[6:] * 4)
    train_pairs.extend(curated_i[8:] * 4)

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

    rewrite_ratio = sum(1 for s, d in train_pairs if s != d) / len(train_pairs)
    print(f"[dataset] Wrote {len(train_pairs)} train pairs ({rewrite_ratio:.1%} rewrite, {1-rewrite_ratio:.1%} identity) -> {train_path}")
    print(f"[dataset] Wrote {len(val_pairs)} val pairs -> {val_path}")


if __name__ == "__main__":
    main()
