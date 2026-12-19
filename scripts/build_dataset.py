#!/usr/bin/env python3
"""
Build a diverse, real-Japanese denoising + identity dataset for fine-tuning `ljack`'s
T5 naturalizer without overfitting to synthetic templates.

Sources:
  1. Real Japanese sentences extracted from `kunishou/databricks-dolly-15k-ja` (cached locally)
     - ~70% exact identity pairs across diverse endings (requests, questions, conditionals,
       negations, explanations, technical prose) so natural Japanese is copied verbatim.
     - ~30% realistic denoising pairs created by injecting Claude-style translationese noise
       into real natural Japanese sentences + hand-curated technical Japanese rewrite pairs.

Outputs:
  - data/train.jsonl
  - data/val.jsonl
"""

import json
import random
import re
from pathlib import Path
from huggingface_hub import hf_hub_download


# Sentences containing these patterns must NOT be placed into the identity (copy-as-is) set
TRANSLATIONESE_MARKER_RE = re.compile(
    r"(?:することができます|することが可能です|することが可能になります|を行う必要があります"
    r"|を行うことができます|という点において|という観点において|に関して言えば"
    r"|することによって|することにより|であるため、|重要な点として、|注目すべきは、"
    r"|特筆すべきは、|特筆すべき点として、|興味深いことに、|結論から言うと、)"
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

# Hand-curated diverse technical rewrite pairs (strictly meaning-preserving!)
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
        "注目すべきは、非同期I/Oを活用することによって複数のストリームを同時に処理することが可能になるという点です。",
        "非同期I/Oを使うと、複数のストリームを同時に処理できるようになります。",
    ),
    (
        "特筆すべき点として、ONNX RuntimeはCPU環境においても高速な推論を実行することができます。",
        "ONNX RuntimeはCPU環境でも高速に推論できます。",
    ),
    (
        "この問題に対処するためには、まずログファイルを確認する必要があります。",
        "この問題に対処するには、まずログファイルを確認する必要があります。",
    ),
    (
        "このエラーは、ネットワーク接続の不安定さによって引き起こされる可能性があります。",
        "このエラーは、ネットワーク接続が不安定なせいで起きる可能性があります。",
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
        "さらに、非同期I/Oを使えば、複数のSSEストリームを同時に処理できるようになります。",
    ),
    (
        "結論から言うと、ONNXモデルと整合性ガードを組み合わせることが最も効果的です。",
        "結論として、ONNXモデルと整合性ガードの組み合わせが一番効果的です。",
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
        "認証ヘッダをそのまま転送することによって、既存の認証フローを維持することができます。",
        "認証ヘッダをそのまま転送すれば、既存の認証フローを維持できます。",
    ),
    (
        "興味深いことに、この手法は追加のAPIコストをかけることなく適用することが可能です。",
        "この手法は追加のAPIコストをかけずに適用できます。",
    ),
]

# Hand-curated natural technical & conversational Japanese sentences to preserve verbatim
CURATED_IDENTITY_SENTENCES = [
    "CSS（Cascading Style Sheets）は、Webページの見た目を決めるための言語です。",
    "CSS（Cascading Style Sheets）は、Webページの見た目を指定する言語です。",
    "HTML：ページの中身と構造を書く（見出し、文章、画像、ボタンなど）",
    "CSS：その見た目をどう見せるかを書く（色、文字の大きさ、配置、背景、アニメーションなど）",
    "JavaScript：動きや処理を書く（クリックしたときの反応など）",
    "セレクタ：どの要素に当てるか（h1、.クラス名、#ID名 など）",
    "プロパティ：何を変えるか（color、margin、padding など）",
    "値：どう変えるか（red、10px、center など）",
    "色やフォント、文字サイズを変える",
    "レイアウトを組む（flexbox や grid で横並び・格子状に配置するなど）",
    "画面の大きさに合わせて見た目を変える（スマホ対応＝「レスポンシブデザイン」と呼びます）",
    "アニメーションやホバー時の変化をつける",
    "家にたとえると、HTMLは骨組みや間取り、CSSは壁紙や色です。",
    "「どの要素に（セレクタ）」「何を（プロパティ）」「どうする（値）」という形で書きます。",
    "「段階的に流れ落ちる」という意味で、同じ要素に複数のルールが当たったときに、どれを優先するかを決める仕組みを指します。",
    "たとえば、より細かく指定したルールや、後に書いたルールが優先されます。",
    "もっと詳しく知りたい部分（実際の作り方など）があれば聞いてください。",
    "他にも気になる点があれば遠慮なく聞いてください。",
    "特定の書き方や設定について知りたいことがあれば教えてください。",
    "まずは手元で試してみてください。",
    "問題が再現するかどうか確認してみましょう。",
    "この設定で問題ありませんか？",
    "どちらの方式を使いたいですか？",
    "この CSS を当てると、見出し「こんにちは」が赤い大きな文字で中央に表示されます。",
    "__LJACK_PH_0__ を実行すると、ローカルプロキシが起動します。",
    "設定は __LJACK_PH_0__ と __LJACK_PH_1__ の2か所で管理します。",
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
                # Skip fragments that look cut off or noisy
                if s.count("（") != s.count("）") or s.count("(") != s.count(")"):
                    continue
                if s.count("「") != s.count("」"):
                    continue
                if s in seen:
                    continue
                seen.add(s)
                sentences.append(s)
    return sentences


def inject_structural_translationese(clean_sentence: str, rng: random.Random) -> str | None:
    """
    Corrupt a REAL natural Japanese sentence with structural Claude-style translationese
    (verb/connector bloat) so the model learns realistic denoising `(noisy -> clean)`.
    """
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
    # Occasionally combine structural translationese with a filler opener
    if (
        chosen.endswith("。")
        and not chosen.endswith(("ください。", "ましょう。", "か。"))
        and len(chosen) <= 85
        and rng.random() < 0.25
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
    rng = random.Random(2026)
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    dolly_sentences = load_dolly_sentences()
    print(f"[dataset] Loaded {len(dolly_sentences)} unique real Japanese sentences from Dolly-15k-ja")

    # Separate clean sentences (no translationese markers) for identity & denoising
    clean_pool = [s for s in dolly_sentences if not TRANSLATIONESE_MARKER_RE.search(s)]
    rng.shuffle(clean_pool)

    # Bucket sentences by speech act / style so requests, questions, conditionals, negations are richly represented!
    requests = [s for s in clean_pool if re.search(r"(?:ください|ましょう)[。！!]?$", s)]
    questions = [s for s in clean_pool if re.search(r"(?:[？?]|(?:でしょうか|ますか|ですか)[。]?)$", s)]
    negations = [s for s in clean_pool if re.search(r"(?:ません|ない|ありません|できません)[。！!]?$", s)]
    conditionals = [s for s in clean_pool if re.search(r"(?:あれば|すれば|場合は|ときは|なら)", s)]
    ascii_tech = [s for s in clean_pool if re.search(r"[A-Za-z]{2,}", s)]

    print(
        f"[dataset] Clean pool={len(clean_pool)} | requests={len(requests)}, questions={len(questions)}, "
        f"negations={len(negations)}, conditionals={len(conditionals)}, ascii={len(ascii_tech)}"
    )

    # Pass 1: Collect structural translationese denoising pairs across ALL real sentences
    structural_pairs = []
    used_for_denoise = set()
    for s in clean_pool:
        noisy = inject_structural_translationese(s, rng)
        if noisy:
            structural_pairs.append((noisy, s))
            used_for_denoise.add(s)
            if len(structural_pairs) >= 1650:
                break

    # Pass 2: Add ~450 filler-opener-only denoising pairs from remaining clean sentences
    filler_pairs = []
    for s in clean_pool:
        if s in used_for_denoise:
            continue
        noisy = inject_filler_only(s, rng)
        if noisy:
            filler_pairs.append((noisy, s))
            used_for_denoise.add(s)
            if len(filler_pairs) >= 450:
                break

    denoising_pairs = structural_pairs + filler_pairs
    print(f"[dataset] Denoising pairs: structural={len(structural_pairs)}, filler_only={len(filler_pairs)}")

    # Build diverse identity pool (~5500 unique real sentences, stratified across speech acts)
    identity_candidates = []
    seen_id = set()

    def add_bucket(bucket, limit):
        added = 0
        for s in bucket:
            if s in seen_id:
                continue
            seen_id.add(s)
            identity_candidates.append((s, s))
            added += 1
            if added >= limit:
                break

    add_bucket(requests, 900)
    add_bucket(questions, 900)
    add_bucket(conditionals, 700)
    add_bucket(negations, 800)
    add_bucket(ascii_tech, 900)
    add_bucket(clean_pool, 5400 - len(identity_candidates))

    rng.shuffle(denoising_pairs)
    rng.shuffle(identity_candidates)

    # Hold out clean validation set (150 denoising + 200 diverse unseen identity)
    val_denoise = denoising_pairs[:150]
    train_denoise = denoising_pairs[150:]

    val_identity = identity_candidates[:200]
    train_identity = identity_candidates[200:]

    # Mix in curated technical Japanese pairs (small upsample x4 in train, held-out probe in val)
    curated_r = CURATED_REWRITE_PAIRS.copy()
    curated_i = [(s, s) for s in CURATED_IDENTITY_SENTENCES]

    val_pairs = val_denoise + val_identity + curated_r[:5] + curated_i[:6]
    train_pairs = train_denoise + train_identity + (curated_r[5:] * 4) + (curated_i[6:] * 3)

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
