# Plan projektu i podział zadań — GDF

Ten dokument określa zakres techniczny projektu **GDF (Grocery Demand Forecasting and Perishable Inventory Risk Analysis)**, podział obowiązków w 5-osobowym zespole oraz harmonogram realizacji prac.

## 1. Zakres projektu: 5 głównych sektorów

System jest zaprojektowany jako 5-etapowy potok przetwarzania danych — od surowych plików CSV ze zbioru Walmart M5 aż po rekomendacje zamówień uwzględniające ryzyko, wykresy oraz raport końcowy. Każdy sektor odpowiada bezpośrednio za konkretne moduły w repozytorium i realizuje nasze cztery pytania badawcze.

### Sektor A: Dane i architektura (`src/data_loader.py`, `data/sample/`, `main.py`)

- Wczytanie i przefiltrowanie zbioru Walmart M5 (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) wyłącznie do kategorii spożywczych (`FOODS_1`, `FOODS_2`, `FOODS_3`).

- **Optymalizacja zakresu:** ponieważ pełny zbiór M5 zawiera ~30 000 produktów w okresie ~1 940 dni oraz niemal 7 milionów wierszy cen, uruchomienie czystego Pythona na całości byłoby bardzo wolne. Zawęzimy główną analizę do **1–2 wybranych sklepów** (np. `CA_1`, `TX_1`) w kategoriach `FOODS` oraz wygenerujemy lekką próbkę w `data/sample/` do szybkich testów lokalnych.

- Zdefiniowanie wspólnego **kontraktu danych** (dokładnych struktur słowników/obiektów zwracanych przez `data_loader.py`), aby cały zespół mógł pisać swoje moduły równolegle.

### Sektor B: Eksploracja danych i wpływ świąt (`src/eda.py`)

- Audyt jakości danych: brakujące ceny przed wprowadzeniem produktu do sprzedaży, długie ciągi zer (potencjalne braki na półkach lub wycofanie produktu), anomalie i wartości odstające (outliery).

- Analiza sezonowości tygodniowej (np. weekendowe piki), trendów rocznych oraz **skali krótkoterminowych wzrostów popytu wokół świąt** (Halloween, Thanksgiving, Boże Narodzenie) i dni wypłat SNAP w porównaniu ze zwykłymi tygodniami (_odpowiedź na pytanie badawcze nr 2_).

### Sektor C: Silnik prognozowania popytu na 28 dni (`src/forecasting.py`)

- Implementacja własnych metod prognozowania od zera w oparciu o bibliotekę standardową Pythona: od prostych modeli bazowych (np. _Seasonal Naive_ dla tego samego dnia tygodnia, średnie kroczące) po wygładzanie wykładnicze z sezonowością tygodniową oraz korektą na święta i zmiany cen.

- Walidacja na kroczących oknach 28-dniowych (_backtesting_) z użyciem standardowych metryk błędu (**MAE**, **RMSE**, **WAPE**).

- Przeprowadzenie **eksperymentu z długością historii** — porównanie dokładności modeli uczonych na 30, 90, 180, 365 i 730 dniach wstecz dla różnych podkategorii spożywczych (_odpowiedź na pytanie badawcze nr 4_).

### Sektor D: Symulator magazynu i analiza ryzyka (`src/inventory.py`)

- Zdefiniowanie realistycznych parametrów domenowych dla podkategorii spożywczych: założonych **terminów przydatności (_shelf life_)** w dniach, stałego **czasu dostawy (_lead time_)** oraz **zapasu bezpieczeństwa (_safety stock_)**.

- Budowa dziennego symulatora magazynu opartego na regułach wydawania **FIFO/FEFO** (np. z użyciem `collections.deque`): przyjmowanie zamówień po upływie _lead time_, realizacja dziennego popytu z najstarszych partii oraz zliczanie **utraconej sprzedaży (_lost sales_)** i **przeterminowanego towaru (_spoilage_)**.

- Zastosowanie mechanizmu wygładzania zamówień w celu uniknięcia gwałtownych wahań wielkości dostaw oraz generowanie rekomendacji: co domówić, co ograniczyć, a na co przygotować się przed pikiem świątecznym (_odpowiedź na pytania badawcze nr 1 i 3_).

### Sektor E: Wizualizacja, testy i raport (`src/visualization.py`, `tests/`, `docs/`)

- Generowanie wykresów diagnostycznych i wynikowych: prognoza vs. rzeczywista sprzedaż, porównanie skoków świątecznych, **krzywa kompromisu między psuciem się towaru a brakami na półce (_spoilage vs. lost sales_)** dla różnych poziomów _safety stock_ oraz błąd prognozy w zależności od długości historii.

- Pisanie testów jednostkowych z użyciem wbudowanego modułu `unittest` (np. weryfikacja kolejności przeterminowania w FIFO, dokładnego opóźnienia dostawy o _lead time_ oraz obsługi przypadków brzegowych dla serii z samymi zerami).

- Bieżące prowadzenie raportu projektu w folderze `docs/`, dokumentującego dane, założenia, algorytmy, wyniki oraz procentowy wkład każdego członka zespołu.

## 2. Podział ról i zadań w zespole

| Rola                               | Przypisana osoba | Główne obowiązki                                                                                                                                          | Moduły                                      | Poziom trudności kodu                               |
| :--------------------------------- | :--------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------ | :-------------------------------------------------- |
| **Osoba 1**                        | Daniel Pardej    | Fundament danych (`data_loader` + `sample`), wspólne kontrakty danych, **symulator magazynu FIFO/FEFO i ryzyka**, integracja `main.py`, Code Review PR-ów | `data_loader.py`, `inventory.py`, `main.py` | Wysoki (architektura i symulacja)                   |
| **Osoba 2 (Prognozowanie)**        | _[Do ustalenia]_ | **Silnik prognozowania 28-dniowego**, metryki błędu (MAE/RMSE/WAPE), backtesting oraz eksperyment z długością historii (RQ4)                              | `forecasting.py`                            | Wysoki (matematyka i algorytmy)                     |
| **Osoba 3 (Analityka / EDA)**      | _[Do ustalenia]_ | Badanie kompletności danych, wykrywanie zer i anomalii, statystyki kategorii oraz analiza pików świątecznych i SNAP (RQ2)                                 | `eda.py`                                    | Średni / przystępny (pętle, słowniki, `statistics`) |
| **Osoba 4 (Wizualizacje)**         | _[Do ustalenia]_ | Wykresy dla EDA, prognoz, kompromisu _spoilage vs. lost sales_ i długości historii; materiały graficzne do raportu                                        | `visualization.py`, `docs/`                 | Przystępny (praca na gotowych wynikach)             |
| **Osoba 5 (Testy i dokumentacja)** | _[Do ustalenia]_ | Testy jednostkowe (`unittest`) dla kluczowych modułów, tabela założeń domenowych (_shelf life_ i _lead time_), struktura raportu i spójność dokumentacji  | `tests/`, `docs/`                           | Przystępny (testowanie i dokumentacja)              |

## 3. Harmonogram prac

Aby uniknąć konfliktów przy łączeniu kodu, prace dzielimy na trzy kolejne fazy:

### Faza 1: Tydzień 1 — Fundament (Priorytet)

- **Osoba 1 (heryod / Daniel / ja):** finalizuje wspólne struktury danych, implementuje podstawowe wczytywanie CSV w `data_loader.py` i wrzuca lekką próbkę testową do `data/sample/`.

- **Osoba 2:** rozpisuje w GitHub Issue wzory 2–3 metod prognozowania (wyłącznie biblioteka standardowa) oraz metryk błędu (MAE/WAPE).

- **Osoba 3:** przygotowuje listę sprawdzeń jakości danych oraz porównań świątecznych do `eda.py` na podstawie `calendar.csv`.

- **Osoba 4:** ustala sposób generowania wykresów (np. czysty Python i generowanie SVG vs. uzgodniona biblioteka graficzna) oraz szkicuje listę 5–6 kluczowych wykresów do raportu.

- **Osoba 5:** opracowuje tabelę założeń domenowych (dni przydatności _shelf life_ dla podkategorii `FOODS_1/2/3`, domyślny _lead time_) oraz stawia szkielet pierwszego testu w `tests/`.

### Faza 2: Tygodnie 2–3 — Równoległa implementacja

- Każdy członek zespołu pracuje niezależnie na swoim branchu (`dev/<imie>`), korzystając z tej samej próbki w `data/sample/` i tego samego formatu wyjściowego z `data_loader.py`.

- Zmiany są regularnie scalane do `main` poprzez małe, konkretne Pull Requesty powiązane z zadaniami w GitHub Issues.

### Faza 3: Tydzień 4+ — Integracja, pełne uruchomienie i raport końcowy

- Spięcie wszystkich modułów w `main.py` i uruchomienie pełnego potoku na wybranym podzbiorze sklepów z `data/raw/`.

- Wygenerowanie finalnych wykresów, udzielenie odpowiedzi na wszystkie cztery pytania badawcze popartych wynikami liczbowymi, domknięcie testów jednostkowych oraz ukończenie raportu (wraz z zestawieniem `%` wkładu członków zespołu) do paczki ZIP.
