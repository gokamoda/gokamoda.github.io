# CVのデータと表示

- `/cv/` はJA（日本語）、`/cv/en/` はEN。両方とも `_includes/cv-page.html` から生成する。
- PDF・印刷は現在のページの言語を使用する。
- 言語スイッチは `/cv/` と `/cv/en/` の先頭へ移動し、章・実績のハッシュは引き継がない。保存した言語はヘッダーのCVリンクに適用し、明示的に開いたURLはリダイレクトしない。
- 学歴は `_data/cv_education.yml`、見出し・定型句は `_data/cv_labels.yml`、論文・経歴は `collections/` の既存コレクションで管理する。
- 翻訳のある文言は `{en: ..., ja: ...}`。JAでは日本語、ENでは英語。片方しかなければ存在する文言を表示し、同じ文言は重複表示しない。既存の文字列もそのまま使用できる。
- 論文題名・著者名は原表記を維持する。未登録の英訳は自動生成しない。

## 受賞

受賞情報は該当する学歴・論文・経歴の `awards` に一度だけ記入する。Awards一覧は `_includes/cv-awards.html` で元データからビルド時に集約する。JavaScriptや表示HTMLには依存しない。

```yaml
venue_label: "YANS 2026"
awards:
  - name:
      en: Encouragement Award
      ja: 奨励賞
    year: 2026
    month: 8
    url: https://yans.anlp.jp/entry/award
    selection:
      recipients: 22
      candidates: 231
```

- 賞名・英訳・URL・選出数をAwards用の別ファイルに複製しない。
- `venue_label` は論文に会議略称と年を保存する。賞名の翻訳から会議を推測しない。
- 日付は `date: "YYYY-MM"` を優先し、なければ賞のyear/month、次に元の実績の年月を使う。
- `include_in_awards: false` は元の実績欄にのみ表示する。
- `first_author_recipient: true` は筆頭著者受賞の注記を付ける。前のフラグとは独立。
- リンク先は学歴の明示的なid、または論文・経歴のファイル名に基づく固定ID。ファイル名を変えるときは既存リンクに注意する。
- 正式英語名が確認できない学校名などは原表記を保持する。スポンサー賞などの英訳は説明用訳を含む。

## 検証

`JEKYLL_NO_BUNDLER_REQUIRE=true bundle exec ruby script/check-cv.rb`

ローカルのレイアウトとスタイルでビルドし、JA/ENの受賞件数・除外指定・日付順・元実績へのリンク・空欄・言語表示を確認する。ブラウザでも言語切り替えと印刷を確認する。

## 賞名の英語表記の出典

`name_en_status` と `name_en_source` に確認結果を保存する（表示用の文言には含めない）。

- `official`: 主催学会の英語規定。NLPの優秀賞は Best Paper Award、若手奨励賞は Young Researcher Award。最優秀賞は規定上 Best Paper Award (first place) と区別される。
- `institutional`: 受賞者の所属機関による英語発表。YANSの奨励賞は東北大学NLPグループの2024・2026年の受賞報告に合わせ Researcher Encouragement Award、デモ賞は Demo Award。YANS主催者が定めた正式英語名と確認できたわけではない。
- `translation`: 主催者の日本語名からの説明用訳。Nikkei CDIO Office Award、Recruit Co., Ltd. Award が該当。確認した主催者ページでは正式英語名を確認できていない。

研究科長賞の Dean Award は、東北大学情報科学研究科の研究室・電気通信研究所の英語ニュースにも使用例がある（https://www.riec.tohoku.ac.jp/en/award-en/2020032702/）。Early Graduation は早期卒業という実績の英訳であり、正式な賞名ではない。

## 会議名・学校名・リンクラベル

- 国内会議の `proceedings_title` も `{en, ja}` とし、`proceedings_title_en_source` に英語名の確認先を保存する。
- NLP 2023–2026は各年の主催者の書誌情報、JSAI 2024は主催者の英語ページに基づく（`official`）。
- YANS 2024・2026は東北大学NLPグループの英語開催報告、IBIS 2024は東京大学RCAST AI Labの開催報告に基づく（`institutional`）。YANS 2025は同じ名称形式の回次を変更したもの（`derived`）。主催者による英語名と区別する。
- 群馬県立中央中等教育学校の英語名は公式サイト https://chuo-ss.gsn.ed.jp/ 掲載の Gunma Prefectural Chuo Secondary School。
- リンク名は文字列または `{en, ja}`。共通テンプレート `cv-links.html` で言語選択し、画像のaltにも適用する。
- 会議プログラムへのボタンは `YANS 2026`、`NLP 2026`、`IBIS 2024` のように略称と年を表示する。URLは既存のプログラムへのリンクを維持する。
