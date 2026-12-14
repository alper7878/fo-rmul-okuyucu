# Formül Okuyucu

Fotoğraftaki matematik formülünü cihazda (tarayıcıda) LaTeX metnine çeviren küçük, bağımsız program.
Sınav Çözüm uygulaması bunu ayrı bir sayfa olarak çağırır; iki program arasında yalnız resim ve düz metin (LaTeX) gider.

| | |
|---|---|
| Model | [alephpi/FormulaNet](https://huggingface.co/alephpi/FormulaNet) — Texo projesi ([alephpi/Texo](https://github.com/alephpi/Texo)), AGPL-3.0 |
| Çalıştırıcı | [Transformers.js](https://github.com/huggingface/transformers.js), Apache-2.0 |
| Lisans | **AGPL-3.0** (LICENSE) — bu klasörün kaynağı herkese açıktır |

Kullanım (çağıran sayfa):
```js
çerçeve.contentWindow.postMessage({ tip: "formul-oku", id: 1, resim: dosya }, "*");
// geri: { tip: "formul-okuyucu", id: 1, durum: "iniyor" | "tamam" | "hata", latex, yuzde }
```
