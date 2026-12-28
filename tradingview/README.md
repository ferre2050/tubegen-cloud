# 3EMA Expert Scalper (TradingView, Pine v6)

Fristående indikator byggd på reglerna i "Teknik 3EMA Expert". Koden finns i `3ema_expert_scalper.pine`.

## Installera

1. Öppna tradingview.com i en webbläsare på dator (Pine Editor finns inte i mobilappen).
2. Öppna en guldgraf, till exempel XAUUSD, och sedan **Pine Editor**.
3. Klistra in hela filen, spara och välj **Add to chart**.
4. Larm: skapa ett larm på indikatorn med villkoret **Any alert() function call**. Det täcker KÖP, SÄLJ, TP och SL.

## Profiler

- **Max avkastning** (standard): optimerad på guld.
- **Original**: alla regler från bilderna, oförändrade.
- **Egna**: värdena under "Egna" i inställningarna.

| | Original | Max avkastning |
|---|---|---|
| EMA 8 / 21 / 125 i linje, pris på rätt sida | Ja | Ja, och EMA 125 måste luta åt rätt håll |
| Struktur, pullback, choppy, avstånd till EMA, nyheter | Ja | Av |
| Bekräftande candle | Bryter föregående candle eller pin bar | Stänger i trendens riktning bortom EMA 8 |
| Utrymme till motstående S/R | 1 x risken | 0,5 x risken |
| SL | Bakom 10 candles + 0,2 ATR, fast | Bakom 3 candles, släpar sedan efter |
| TP1 / TP2 / TP3 | 1 / 2 / 3 x risken | 2 / 5 / 15 x risken |

Siffror som inte står i bilderna (till exempel gränser för "platt" och "för långt") är valda värden.

## Resultat på osedd data

Optimerat på april 2025 - augusti 2026. Tabellen visar **september - december 2026**, som optimeringen inte använde.
Avkastning per månad med 1 % risk per affär, utan ränta på ränta och **utan spread och avgifter**.

| Tidsram | Original TP3 | Max TP1 | Max TP2 | Max TP3 | Max winrate TP1 / TP3 | Affärer/mån (Max) | Vinst per affär i dollar |
|---|---|---|---|---|---|---|---|
| 1 min | +5,9 % | +133 % | +311 % | **+346 %** | 36 % / 34 % | 2 387 | 0,20 |
| 2 min | -1,1 % | +59 % | +102 % | +87 % | 36 % / 34 % | 1 196 | 0,16 |
| 3 min | +4,7 % | +43 % | +46 % | +54 % | 36 % / 34 % | 804 | 0,19 |
| 5 min | +6,0 % | +30 % | +30 % | +23 % | 37 % / 35 % | 476 | 0,19 |
| 10 min | +0,8 % | +10 % | +18 % | +13 % | 34 % / 33 % | 231 | 0,34 |
| 15 min | +7,1 % | +6 % | -3 % | +5 % | 36 % / 33 % | 163 | 0,23 |

- "Vinst per affär" är den kostnad per uns guld och affär (spread + avgifter) som gör TP3-resultatet till noll.
- 1, 2 och 3 min har 95 %-intervall helt över noll. 5, 10 och 15 min har det inte.
- Största nedgång under perioden för Max TP3 med 1 % risk: 57 % på 1 min, 32 % på 3 min, 34 % på 15 min.
- Winrate räknar en affär som vinst om den stängs med plus, även när den släpande SL:en tar ut den före TP.

## Så gjordes optimeringen

- Data: Binance PAXGUSDT-perpetual (apr 2025 - jan 2026) och XAUUSDT-perpetual (jan - dec 2026), begränsat till XAUUSD:s handelstider.
- 52 av 454 handelsdagar togs bort eftersom marknaden stod nästan still, bland annat långfredagen och juldagen. En första körning med dem gav för höga resultat och kasserades.
- Facit öppnades en gång före och en gång efter datarensningen. Inställningarna ändrades inte däremellan.
- Sökningen avbröts när inget enskilt byte längre gav en tydlig förbättring i båda halvorna av träningsperioden. En ännu tätare SL ger högre siffror, men mindre vinst per affär i dollar.
- Fyllnadspriser kontrollerade mot tickdata för 9 dagar: cirka 0,02 dollar sämre än i testet per affär.
- Träffas SL och TP i samma candle räknas det som SL.

## Originalprofilen, 12 jan - 25 dec 2026

Total avkastning för hela perioden, helgdagarna borträknade.

| Tidsram | Affärer | TP1 | TP2 | TP3 |
|---|---|---|---|---|
| 1 min | 2 206 | 49,7 % / -14,7 % | 34,3 % / +56,7 % | 26,2 % / +92,7 % |
| 2 min | 1 127 | 53,5 % / +77,3 % | 34,9 % / +50,0 % | 26,2 % / +51,0 % |
| 3 min | 767 | 52,2 % / +32,7 % | 32,9 % / -11,3 % | 25,7 % / +20,7 % |
| 5 min | 454 | 54,2 % / +36,3 % | 32,2 % / -17,7 % | 26,4 % / +24,2 % |
| 10 min | 218 | 53,2 % / +14,0 % | 33,0 % / -2,0 % | 27,6 % / +23,0 % |
| 15 min | 140 | 53,6 % / +10,0 % | 34,3 % / +4,0 % | 31,4 % / +36,0 % |

Winrate / avkastning.
