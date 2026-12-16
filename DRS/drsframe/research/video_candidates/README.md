# Tre candidati per il video di 3 minuti (29 novembre 2026)

`make_candidates.py` genera tre storyboard da 7 frame (1920x1080) con lo stesso stile del video
staff (`DESIGN.md`). I numeri vengono dalla run v0.2 (`result.pkl`) o dai README di `research/`,
citati accanto a ogni costante nello script.

```
python DRS/drsframe/research/video_candidates/make_candidates.py ^
    --result cache/result.pkl --data data/matches --cache cache --out out/video_candidates
```

Uscita: `out/video_candidates/<candidato>/NN_<frame>.png` e `<candidato>_storyboard.png`.
L'episodio di esempio e' il n. 5 della top-10 (Auckland FC contro Melbourne Victory, #14 Valadon).
Senza `--clips` lo script rende anche la clip (circa un minuto).

## A. Shots are not the defence (per chiunque)

Parte dal paradosso e arriva alla classifica. E' quello che risponde a tutti e quattro i punti
richiesti: si vede la ricerca, la clip staff e' dentro, regge senza conoscenze tecniche, e il
tema (risposta difensiva contro tiri concessi) e' dichiarato nel primo frame.

| tempo | frame | voice-over (inglese) |
|---|---|---|
| 0:00-0:10 | title | "Shots conceded are the usual verdict on a defence. They are the wrong one." |
| 0:10-0:35 | same_shots | "Western United and the Mariners concede about twelve shots a match. Western United leave ten percent less space than an average defence; the Mariners six percent more." |
| 0:35-0:55 | load | "Shots follow the attack you face. Responding well is something else, and it does not depend on who you play." |
| 0:55-1:35 | method | "Ten times a second drsframe asks: how much space would an average defence leave here, seeing only the attack? Then it measures how much space this defence actually left. The ratio is the response." |
| 1:35-2:05 | key (clip) | Clip dell'episodio con le sue tre frasi; nessun voice-over sopra il fermo immagine. |
| 2:05-2:35 | proof | "It is steadier than shots, it predicts shots, and it holds without Auckland." |
| 2:35-3:00 | league | "The whole league, by space left. drsframe is open source: one command turns tracking data into these clips." |

## B. The coach's board (per lo staff)

Mette al centro la leggibilita': insegna a leggere la lavagna in tre sguardi, poi mostra la clip,
il confronto con la risposta migliore vista e la pagina di una squadra. La ricerca resta sullo
sfondo: e' il piu' forte sul "per chi", il piu' debole sul "perche' e' affidabile".

| tempo | frame | voice-over |
|---|---|---|
| 0:00-0:10 | title_b | "Who was free, and who should have closed him down?" |
| 0:10-0:45 | three_looks | "Read every clip in three looks: who is involved, who tracks whom and how far away, where the ball can go." |
| 0:45-0:55 | intro | (scheda dell'episodio, letta) |
| 0:55-1:40 | key (clip) | (clip) |
| 1:40-2:10 | compare | "The same attack, defended by the best response seen elsewhere in the league." |
| 2:10-2:35 | team_sheet | "A team, match by match: where the space came from." |
| 2:35-3:00 | staff_gets | "What a staff gets from one command." |

## C. What the research found (per la giuria)

Un rapporto di ricerca in tre minuti: cinque domande, test, limiti dichiarati (parametri misurati
ma non adottati, palla alta ancora debole). E' il piu' completo sul metodo, il meno immediato per
un pubblico non tecnico.

| tempo | frame | voice-over |
|---|---|---|
| 0:00-0:10 | title_c | "Five questions we asked the tracking data." |
| 0:10-0:40 | questions | Le cinque risposte, una frase ciascuna. |
| 0:40-1:10 | method | Come in A. |
| 1:10-1:35 | load | "Not the strength of the attack." |
| 1:35-2:05 | running | "Pressure wins the ball and depends on how much you run. Coverage stops the shot and depends on where you run." |
| 2:05-2:30 | physics | "Speeds measured from the data. What did not work, and why the defaults stay." |
| 2:30-3:00 | key (clip) | "And this is what it looks like for a coach." |

## Consiglio

A come struttura, prendendo da B il frame `three_looks` al posto di 10 secondi del metodo
(la giuria deve capire la lavagna prima di vedere la clip) e da C il frame `running` come
chiusura della prova, se il tempo lo permette. Il README della submission puo' riusare gli
stessi grafici: `same_shots` e `league` sono i due candidati naturali per le 2 figure ammesse.

## Note sui numeri

- Le percentuali di spazio sono X/X̂ (spazio lasciato diviso spazio atteso), non il DRF pesato:
  sono la stessa misura mostrata nelle clip. L'ordine delle squadre e' molto simile al DRF.
- "Is it real?" usa la risposta nei 2 s prima della corsa (OR 0,861, 14% di probabilita' in
  meno per deviazione standard), cosi' il confronto con la prova senza Auckland (0,854) e'
  sullo stesso test.
- Correlazione tiri-pericolo affrontato: Spearman +0,82 su 40 squadre-partita (ricalcolata qui);
  risposta contro carico esterno +0,07 (test B2 di `load_vs_response`).
