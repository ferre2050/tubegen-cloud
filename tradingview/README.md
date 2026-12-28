# 3EMA Expert Scalper (TradingView, Pine v6)

Fristående indikator byggd på reglerna i "Teknik 3EMA Expert". Koden finns i `3ema_expert_scalper.pine`.

## Installera

1. Öppna tradingview.com i en webbläsare på dator (Pine Editor finns inte i mobilappen).
2. Öppna en guldgraf, till exempel XAUUSD, och sedan **Pine Editor**.
3. Klistra in hela filen, spara och välj **Add to chart**.
4. Larm: skapa ett larm på indikatorn med villkoret **Any alert() function call**. Det täcker KÖP, SÄLJ, TP och SL.

## Så tolkades reglerna

| Regel i bilderna | I indikatorn |
|---|---|
| Pris över/under EMA 125, EMA 8 mot EMA 21, alla i linje | Samma |
| Struktur HH-HL / LH-LL | De två senaste swing-topparna och swing-bottnarna |
| Pullback till EMA 8/21 eller stöd/motstånd | Beröring inom de 3 senaste candlarna |
| Bekräftande candle | Stänger bortom föregående candle, eller pin bar |
| Choppy | Fler än 2 EMA 8/21-kors på 30 candles blockerar |
| Platt EMA / sidledes | EMA 125 måste luta minst 0,3 ATR på 10 candles |
| För långt från EMA | Högst 1,5 ATR från EMA 21 |
| För nära motstående S/R | Minst 1 x risken i utrymme |
| Nyheter | Blockerar runt 08:30 och 14:00 New York-tid alla dagar |
| SL bakom swing low/high | Lägsta/högsta på 10 candles + 0,2 ATR |
| Target | TP1, TP2, TP3 = 1, 2, 3 x risken |

Siffrorna i högra kolumnen anges inte i bilderna. De är valda värden och går att ändra i inställningarna.

## Backtest på guld

- Data: Binance XAUUSDT (guld-perpetual), 1-minutscandles, 12 jan – 25 dec 2026, begränsat till de tider då XAUUSD handlas.
- Avkastning = summan av alla affärer med 1 % risk per affär, utan ränta på ränta. Varje TP räknas som om hela positionen stängs där.
- Inga spreadar, avgifter eller slippage är medräknade.
- Träffas SL och TP i samma candle räknas det som SL.

| Tidsram | Affärer | TP1 winrate | TP1 avk. | TP2 winrate | TP2 avk. | TP3 winrate | TP3 avk. |
|---|---|---|---|---|---|---|---|
| 1 min | 2211 | 49,7 % | -17,7 % | 34,2 % | +51,7 % | 26,1 % | **+87,8 %** |
| 2 min | 1130 | 53,5 % | **+76,3 %** | 34,9 % | +50,0 % | 26,2 % | +52,0 % |
| 3 min | 768 | 52,3 % | +35,7 % | 33,1 % | -6,3 % | 25,8 % | +23,7 % |
| 5 min | 455 | 54,3 % | +38,4 % | 32,1 % | -18,7 % | 26,4 % | +23,2 % |
| 10 min | 220 | 53,2 % | +14,0 % | 32,7 % | -4,0 % | 27,4 % | +21,0 % |
| 15 min | 142 | 53,5 % | +10,0 % | 34,0 % | +3,0 % | 31,2 % | +35,0 % |

Största nedgång på vägen: 1 min TP3 55 %, 2 min TP1 19 %, 15 min TP3 10 %.

Fördelen är liten. Av de 18 kombinationerna är 2 min TP1 den enda där 95 %-intervallet ligger helt över noll (+12 % till +143 %), och med 18 försök kan en sådan träff vara slump. Trimmade inställningar från januari–augusti höll inte september–december, så standardvärdena är otrimmade.
