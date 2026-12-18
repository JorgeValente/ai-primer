# Cum funcționează IA modernă (LLM-urile): un ghid introductiv

*Pentru cititori curioși din orice domeniu, cu detalii suplimentare pentru programatori.*

> **Traducere din engleză.** Acest document a fost tradus din versiunea originală în limba engleză din 18 decembrie 2026.
> Versiunea în engleză este cea de referință și este actualizată prima: <https://github.com/JorgeValente/ai-primer>.
> În caz de îndoială sau de diferențe, prevalează textul în engleză.

> **Cum se citește.** Textul nu simplifică, dar ajută: casetele 💡 explică termenii tehnici, iar fiecare exemplu de cod
> este marcat **Pentru programatori** și urmat de o casetă 📖 cu aceeași idee în cuvinte simple. Codul poate fi sărit fără grijă.
>
> **Două părți.** Partea A (secțiunile 1–8) explică modul în care funcționează tehnologia și se schimbă încet.
> Partea B (secțiunea 9) este o imagine datată a pieței și se învechește în câteva luni.
>
> **Imaginea pieței a fost actualizată ultima dată: 6 decembrie 2026.**

---

## Cuprins

**[Rezumat scurt despre IA și de ce nu este inteligentă](#rezumat-scurt-despre-ia-și-de-ce-nu-este-inteligentă)**

1. [Versiunea scurtă](#1-versiunea-scurtă) (include o scurtă istorie, de la Prolog la ChatGPT)
2. [Tokeni: ce vede de fapt modelul](#2-tokeni-ce-vede-de-fapt-modelul)
3. [Transformerul](#3-transformerul)
4. [Antrenarea: cum se face un model](#4-antrenarea-cum-se-face-un-model)
5. [Inferența: cum răspunde un model](#5-inferența-cum-răspunde-un-model)
6. [Parametrii: ce înseamnă de fapt 8B vs 52B](#6-parametrii-ce-înseamnă-de-fapt-8b-vs-52b) (include 6.6, un PC bun de acasă pe ani, 2018–2026)
7. [Amestec de experți (MoE)](#7-amestec-de-experți-moe)
8. [Limite, moduri de eșec și unghiul de securitate](#8-limite-moduri-de-eșec-și-unghiul-de-securitate)
9. [Instantaneu al pieței (decembrie 2026)](#9-instantaneu-al-pieței-decembrie-2026)
10. [Glosar](#10-glosar)
11. [Lecturi suplimentare: oameni, articole, podcasturi și cărți](#11-lecturi-suplimentare-oameni-articole-podcasturi-și-cărți)
12. [Actualizări](#12-actualizări)
13. [Mulțumiri și autori](#13-mulțumiri-și-autori)

---

## Rezumat scurt despre IA și de ce nu este inteligentă

Asistenții conversaționali de IA de astăzi, precum ChatGPT, Claude și Gemini, sunt construiți pe **Modele Mari de
Limbaj** (LLM, din engleză *Large Language Models*): programe antrenate pe o mare parte din tot ce a scris omenirea,
pentru a face un singur lucru extrem de bine, și anume a prezice următoarea bucată de text. Un antrenament suplimentar
îi învață să urmeze cereri, să fie de folos și să rezolve probleme pas cu pas. Rezultatul poate scrie, rezuma, traduce,
explica, programa și argumenta, adesea mai bine decât majoritatea oamenilor, și se îmbunătățește la fiecare câteva luni.

*Pare* inteligent pentru că scrisul omenesc este plin de inteligență: explicații, argumente, soluții și cod. Un model
care a absorbit mii de miliarde de cuvinte din acest scris poate recombina aceste tipare pentru a răspunde la întrebări
pe care nu le-a văzut niciodată. Dar, în sensul obișnuit al cuvântului, **nu este inteligent**:

- **A învățat despre lume doar din text.** A citit descrieri ale lucrurilor, nu le-a cunoscut. Simțul său despre ce
  este adevărat este un simț despre ce *este probabil să fie scris*.
- **Nu are simțul adevărului.** Nu poate deosebi ce știe de ce inventează, așa că poate afirma lucruri false cu
  deplină încredere („halucinație”).
- **Nu învață din experiență.** Cunoștințele sale sunt înghețate când se termină antrenamentul. Fiecare conversație
  începe de la zero, iar funcțiile de „memorie” sunt note lipite înapoi în conversație.
- **Nu are scopuri sau dorințe proprii.** Nu face nimic până nu i se cere. Când un „agent” de IA urmărește un scop,
  acel scop i l-a dat un om.
- **Abilitățile sale sunt inegale într-un mod neomenesc.** Poate redacta un contract juridic și apoi să numere greșit
  literele dintr-un cuvânt, sau să greșească la o ghicitoare simplă formulată neobișnuit.
- **„Gândirea” sa este tot din același material.** Raționamentul pas cu pas al unui model de raționament este tot text
  generat. Ajută mult, dar nu este o minte separată care verifică munca.

O rezervă corectă: nu există o definiție unanim acceptată a inteligenței, experții nu sunt de acord cât de mult
„înțeleg” aceste sisteme, iar granița se tot mută pe măsură ce abilitățile cresc. Cel mai sigur mod de a privi IA de
azi este ca pe o mașină de tipare extraordinar de capabilă: **pricepută, dar nu înțeleaptă**. Folosiți-o ca pe un
instrument puternic și verificați-i munca în tot ce contează. Restul documentului explică cum funcționează și de ce se
comportă astfel.

---

## 1. Versiunea scurtă

> 💡 **În cuvinte simple.** Un **LLM** (Model Mare de Limbaj) este motorul din interiorul ChatGPT, Claude (inclusiv Claude Code) și Google Gemini. Aplicația este mașina; LLM-ul este motorul. „Mare” se referă la dimensiune: miliarde de numere interne învățate din text.

### Piramida IA dintr-o privire

```text
         .       \      |      /       .
           .      \     |     /      .
             .     \    |    /     .
               .    \   |   /    .
                 .   \  |  /   .
                   .  \ ' /  .
                       / \
  - - - - - - -       /   \       - - - - - - -
      .  .  .        /  👁 \        .  .  .
                    /_______\


                /  De definit   \                   § ?   următorul strat: încă necunoscut
               /_ _ _ _ _ _ _ _ _\
              _ __ _ ___ _ __ _ __
             / Aplicații și agenți \                §5    chat, unelte de cod, agenți
            /_______________________\
           /    Raționament (RL)     \              §4.5  modele care „gândesc”
          /___________________________\
         /  Ajustare după preferințe   \            §4.4  RLHF: util, onest, sigur
        /_______________________________\
       /   Ajustare după instrucțiuni    \          §4.3  SFT: urmează cereri
      /___________________________________\
     /            Pre-antrenare            \        §4.1  modelul de bază: următorul token
    /_______________________________________\
   /          Transformer + tokeni           \      §2-3  arhitectura
  /___________________________________________\
 /                 Date + GPU                  \    §4.1  mii de miliarde de cuvinte, calcul uriaș
/_______________________________________________\
```

Citiți-o de jos în sus. Fiecare strat se sprijină pe cel de dedesubt, iar numerele de secțiune arată unde este explicat. La fel ca piramida neterminată de pe bancnota americană de un dolar, vârful nu este terminat:

- **Ochiul** stă în vârful luminos, ca pe bancnota de un dolar. Este singura parte pe care o vede majoritatea oamenilor: aplicația de chat sau asistentul (ChatGPT, Claude, Gemini).
- **Piramida de dedesubt** este neterminată (marginea de sus este zimțată): fiecare an adaugă un strat nou (raționamentul în 2024–2025, agenții în 2025–2026).
- **„De definit”** este un strat provizoriu (bază punctată) între piramidă și vârf: următorul mare progres, pe care nimeni nu-l poate numi încă. Spațiul din jurul lui este partea care încă lipsește.

Un **Model Mare de Limbaj (LLM)** este o funcție foarte mare care primește o bucată de text și întoarce o
probabilitate pentru fiecare posibilă bucată de text următoare. În esență, asta este tot ce face:

**Pentru programatori:**

```
f(previous text) -> probability distribution over the next token
```

> 📖 **Aceeași idee, fără cod.** Imaginați-vă cel mai citit sistem de completare automată din lume. Scrieți „Capitala Franței este”, iar el ordonează toate posibilele bucăți de cuvânt următoare: „Paris” 92%, „un” 3% și așa mai departe. Alege una, o adaugă la text și se întreabă din nou. Un eseu întreg se scrie astfel, câte o bucată de cuvânt pe rând.

Pentru a scrie un răspuns complet, funcția este apelată într-o buclă: se alege următorul token din distribuție, se
adaugă, se apelează din nou. Tot restul ce văd oamenii, precum conversația, programarea, raționamentul și folosirea
uneltelor, este construit pe această buclă.

Ce îl face „mare” este numărul de **parametri**: numerele (ponderile) din interiorul funcției care au fost ajustate în
timpul antrenamentului. Un model „8B” are în jur de 8 miliarde, iar un model „52B” în jur de 52 de miliarde. Mai mulți
parametri înseamnă mai multă capacitate de a stoca cunoștințe și tipare. Înseamnă și mai multă memorie și calcul, iar
rularea costă mai mult.

Nimeni nu scrie regulile într-un LLM. Comportamentul lui vine din antrenamentul pe mii de miliarde de cuvinte și din
rafinarea ulterioară cu exemple și evaluări. De aceea poate fi foarte capabil și totuși să facă greșeli cu încredere.
A învățat cum arată un text plauzibil, nu o bază de date cu fapte verificate.

Restul documentului dezvoltă fiecare dintre aceste propoziții.

### 1.1 Cu ce diferă de IA mai veche (o istorie foarte scurtă)

> 💡 **În cuvinte simple.** **IA** este întregul domeniu care face calculatoarele să facă lucruri ce par inteligente. **Învățarea automată** (*machine learning*) este partea în care calculatorul învață din exemple în loc să urmeze reguli scrise de un om. LLM-urile sunt un tip de învățare automată.

| Când | Abordare | Exemple | Cum funcționa |
|---|---|---|---|
| 1956 – anii '80 | **IA simbolică**, „IA de modă veche” | LISP, **Prolog** (1972), sisteme expert precum MYCIN (medicină) și XCON (configurarea calculatoarelor) | Oamenii scriau fapte și reguli (`parent(X,Y) :- ...`). Un motor logic căuta demonstrații. |
| Sfârșitul anilor '80 – anii '90 | „Iernile IA” și metodele statistice | Filtre de spam bayesiene, arbori de decizie, Deep Blue (șah, 1997) | Sistemele de reguli erau prea fragile și scumpe de întreținut, așa că domeniul a trecut la învățarea probabilităților din date. |
| Anii 2000 | Învățarea automată clasică | SVM, păduri aleatoare, traducere automată statistică | Oamenii proiectau *caracteristicile*, iar calculatorul învăța ponderile. |
| 2012 – 2017 | **Învățarea profundă** (*deep learning*) | AlexNet (imagini, 2012), word2vec, AlphaGo (2016) | Rețelele neuronale au început să învețe și caracteristicile. GPU-urile și seturile mari de date le-au făcut practice. |
| 2017 – 2020 | **Transformerele** și pre-antrenarea | „Attention Is All You Need” (2017), BERT, GPT-2, GPT-3 (2020, 175B) | O singură arhitectură, antrenată pe cantități uriașe de text pentru a prezice următorul token. Scara s-a dovedit cel mai important factor. |
| Nov. 2022 încoace | **Asistenții conversaționali** | ChatGPT, apoi Claude, Gemini și modelele deschise | Aceleași modele, plus ajustare după instrucțiuni și RLHF ca să urmeze cereri (secțiunea 4). Din 2024, RL pentru raționament și agenți. |

**Ce s-a schimbat și de ce a câștigat noua abordare**

- **Reguli scrise de oameni vs tipare învățate din date.** În Prolog cunoașterea se codifică explicit, iar sistemul
  raționează corect *în interiorul* acelei cunoașteri. Un LLM nu primește niciodată reguli. Absoarbe statistic tipare
  din mii de miliarde de cuvinte. Nimeni nu a trebuit să scrie regulile gramaticii, ale stilului de programare sau ale
  medicinei.
- **Fragil vs flexibil.** Sistemele expert eșuau în afara domeniului lor îngust și la orice intrare pe care autorii nu
  o prevăzuseră (greșeli de tipar, formulări ciudate). LLM-urile se descurcă cu limbaj deschis și dezordonat în orice
  domeniu.
- **Exact vs aproximativ.** Acesta este compromisul. Un răspuns Prolog este o demonstrație: determinist, explicabil și
  fie corect, fie „nu”. Un răspuns LLM este o continuare probabilă. Poate fi greșit și totuși să sune sigur, iar nu se
  poate urmări exact de ce a spus ce a spus.
- **Ce a făcut posibilă schimbarea:** internetul (datele), GPU-urile (calcul paralel ieftin) și transformerul (o
  arhitectură care continuă să se îmbunătățească pe măsură ce ambele cresc). Vechea idee a regulilor nu a murit.
  Sistemele moderne combină adesea un LLM cu unelte exacte, precum execuția de cod, bazele de date, calculatoarele sau
  *solver*-ele, unind cele două abordări.

---

## 2. Tokeni: ce vede de fapt modelul

> 💡 **În cuvinte simple.** Un **token** este unitatea de măsură a textului în IA, ca byte-ul pentru stocare sau kWh-ul pentru electricitate. Este aproximativ un cuvânt sau o bucată de cuvânt (circa 4 litere în engleză). Prețurile, limitele și viteza se numără toate în tokeni, iar imaginile sau sunetul sunt și ele transformate în tokeni.

Modelul nu vede caractere sau cuvinte. Vede **tokeni**: identificatori întregi dintr-un vocabular fix (de obicei între
100.000 și 260.000 de intrări) produși de un *tokenizer*, de regulă o variantă de **Byte-Pair Encoding (BPE)**.

- BPE pornește de la bytes și unește repetat perechile vecine cele mai frecvente dintr-un corpus de antrenament.
  Cuvintele comune devin un singur token (`" security"`), iar cele rare se împart în bucăți (`" Coutinho"` -> `" Cout" "inho"`).
- Regulă practică pentru engleză: **1 token ≈ 0,75 cuvinte ≈ 4 caractere**. Codul, româna și chineza folosesc de
  obicei mai mulți tokeni pe cuvânt, așa că același conținut costă mai mult.
- Toate limitele și prețurile sunt în tokeni: **fereastra de context** (câți tokeni poate lua modelul în considerare
  deodată, azi între 128.000 și peste 1 milion), prețurile API (pe milion de tokeni, cu intrarea și ieșirea taxate
  separat) și viteza (tokeni pe secundă).

Efecte secundare de știut:

- Sarcinile la nivel de caracter (numărarea literelor, inversarea cuvintelor, aritmetica exactă cu numere lungi) sunt
  dificile, pentru că modelul nu vede niciodată direct caracterele.
- Fiecare identificator de token corespunde unui vector (un ***embedding***, de exemplu 4.096 de numere zecimale).
  De acolo înainte, modelul face doar algebră liniară cu vectori.

---

## 3. Transformerul

> 💡 **În cuvinte simple.** O **rețea neuronală** este o stivă uriașă de pași matematici simpli (înmulțiri și adunări) ale căror numere sunt ajustate până când rezultatul iese corect. **Transformerul** este proiectul pe care îl folosesc aproape toate modelele moderne de IA, publicat de cercetători Google în 2017. Trucul său principal, **atenția**, îi permite fiecărui cuvânt să privească înapoi la toate cuvintele anterioare pentru a înțelege ce înseamnă împreună, de exemplu la ce se referă „el”.

Aproape orice LLM este un **transformer doar cu decodor** (*decoder-only*; arhitectura „Attention Is All You Need” din
2017, jumătatea de decodor). Conceptual este o stivă de **straturi** (blocuri) identice, între 30 și peste 120. Fiecare
strat rafinează câte un vector pentru fiecare poziție de token:

**Pentru programatori:**

```
tokens -> embeddings -> [ layer 1 ] -> [ layer 2 ] -> ... -> [ layer N ] -> output head -> next-token probabilities

each layer:
    x = x + Attention(norm(x))      # tokens look at earlier tokens
    x = x + FeedForward(norm(x))    # each token is processed on its own (the "MLP")
```

> 📖 **Aceeași idee, fără cod.** Imaginați-vă o linie de asamblare cu 30 până la 120 de stații. Fiecare bucată de cuvânt intră ca o listă de numere. La fiecare stație se întâmplă două lucruri: întâi bucățile de cuvânt își compară notițele cu cele anterioare (atenția: „ce cuvinte anterioare contează pentru mine?”), apoi fiecare este rafinată singură, cu ce a învățat modelul la antrenament. După ultima stație, rezultatul devine lista ordonată a posibilelor bucăți de cuvânt următoare.

### Atenția (amestecarea informației între tokeni)

Pentru fiecare token, stratul calculează trei vectori prin înmulțiri de matrice: o **interogare** (*query*: ce caut),
o **cheie** (*key*: ce conțin) și o **valoare** (*value*: ce transmit). Fiecare token își compară interogarea cu cheile
tuturor tokenilor *anteriori* (produse scalare, apoi *softmax*) și face o medie ponderată a valorilor acestora.

- Este o căutare învățată, „moale”, adresată după conținut, făcută în paralel de multe **capete** (de exemplu 32 până
  la 128), fiecare liber să învețe alt tip de relație (sintaxă, coreferință, „ce variabilă este aceasta”).
- Este **cauzală**: un token poate privi doar înapoi. Asta face cinstită antrenarea pentru prezicerea următorului token.
- Costul crește cu pătratul lungimii secvenței la procesarea cererii. Contextul lung este scump și există multă
  inginerie (FlashAttention, *grouped-query attention*, ferestre glisante, atenție rară și liniară) pentru a-l
  îmblânzi.

### Feed-forward (MLP-ul)

O rețea cu două straturi aplicată fiecărei poziții independent, de obicei de 3–4 ori mai lată decât dimensiunea
modelului. **Aici se află majoritatea parametrilor**, și aici pare stocată mare parte din „cunoaștere”. Este și partea
pe care o înlocuiește Amestecul de Experți (secțiunea 7).

### De ce a câștigat această arhitectură

Antrenarea procesează în paralel toate pozițiile unei secvențe, ceea ce se potrivește perfect cu hardware-ul de matrice
al GPU-urilor. Scalează: performanța crește previzibil pe măsură ce se adaugă parametri, date și calcul (**legile de
scalare**). Există alternative, precum modelele cu spațiu de stări (Mamba) și hibrizii, iar unele modele din 2026 le
amestecă pentru context lung, dar transformerul rămâne coloana vertebrală.

---

## 4. Antrenarea: cum se face un model

> 💡 **În cuvinte simple.** **Antrenarea** este felul în care modelul învață: i se arată text, face o presupunere, i se spune cât de mult a greșit, iar numerele sale interne sunt ajustate puțin. Asta se repetă de mii de miliarde de ori. Producătorul o face o singură dată, cu un cost de milioane; folosirea ulterioară a modelului nu îl schimbă.

Antrenarea înseamnă ajustarea parametrilor prin coborâre pe gradient, astfel încât predicțiile modelului să se
îmbunătățească. Se face în etape.

### 4.1 Pre-antrenarea (partea scumpă)

- **Date:** mii de miliarde de tokeni (modelele moderne folosesc între 15 și peste 40 de mii de miliarde) de text de
  pe web, cărți, cod, articole științifice și, tot mai des, date sintetice generate de alte modele. Curățarea,
  eliminarea duplicatelor și amestecarea datelor sunt o parte importantă a muncii.
- **Obiectiv:** prezicerea următorului token. Funcția de pierdere este entropia încrucișată dintre distribuția prezisă
  și tokenul următor real. Este *auto-supravegheată*: textul este propria sa etichetă, deci nu e nevoie de adnotare umană.
- **Calcul:** circa **6 × parametri × tokeni de antrenare** operații în virgulă mobilă. Un model de 70B pe 15 mii de
  miliarde de tokeni înseamnă circa 6 × 70e9 × 15e12 ≈ 6,3e24 FLOP, adică săptămâni pe mii de GPU-uri și zeci de
  milioane de dolari. Antrenările de vârf sunt de 10–100 de ori mai mari.
- **Rezultat:** un **model de bază**. Este un sistem excelent de completare automată. Știe gramatică, fapte, cod și
  tipare de raționament, dar nu urmează instrucțiuni. Puneți-i o întrebare și s-ar putea să continue cu alte întrebări.

Regula „Chinchilla” (circa 20 de tokeni pe parametru) este dimensiunea de antrenare optimă din punctul de vedere al
calculului. Modelele moderne se antrenează mult peste ea (de exemplu modele de 8B pe peste 15 mii de miliarde de tokeni,
circa 2.000 de tokeni pe parametru). Costă mai mult la antrenare, dar se obține un model mai mic, mai ieftin de rulat
pentru totdeauna.

### 4.2 Antrenarea intermediară (obișnuită din 2024)

O continuare a pre-antrenării pe date selectate, de calitate mai bună: mai mult cod și matematică, documente lungi pentru
a lărgi fereastra de context și urme de raționament. Este puntea dintre modelul de bază brut și post-antrenare.

### 4.3 Ajustarea fină supravegheată (SFT, sau ajustarea după instrucțiuni)

> 💡 **În cuvinte simple.** **Ajustarea fină** înseamnă lecții suplimentare pentru o abilitate anume, după educația generală. **RLHF** (secțiunea următoare) înseamnă învățare din evaluări: oamenii notează răspunsuri, iar modelul este recompensat pentru tipul de răspunsuri preferat de oameni.

Antrenarea continuă pe zeci de mii până la milioane de exemple de forma *(instrucțiune, răspuns bun)*, conversații cu
mai multe replici și apeluri de unelte. Modelul învață rolul de asistent, șablonul de conversație și când să se
oprească. Este ieftin în comparație cu pre-antrenarea. **Distilarea** este o variantă obișnuită: antrenarea unui model
mai mic pe răspunsurile unuia mai mare. Așa ajung modelele mici surprinzător de bune.

### 4.4 Ajustarea după preferințe (RLHF, DPO)

SFT învață formatul. Ajustarea după preferințe învață „mai bine versus mai rău”:

- **RLHF** (învățare prin întărire din feedback uman): oamenii compară două răspunsuri. Un **model de recompensă**
  învață să le prezică preferința, iar LLM-ul este optimizat cu RL (de exemplu PPO) pentru a obține o recompensă mare,
  cu o penalizare dacă se îndepărtează prea mult de modelul SFT.
- **DPO** și metodele înrudite renunță la modelul de recompensă separat și optimizează direct pe perechile de
  preferințe. Este mai simplu și foarte folosit.
- **RLAIF / IA Constituțională**: o parte din evaluări vin de la o IA care judecă după principii scrise, ceea ce este
  mai ieftin și mai consecvent decât doar adnotarea umană.

Această etapă modelează utilitatea, tonul, onestitatea și comportamentul de siguranță (inclusiv refuzurile).

### 4.5 Învățarea prin întărire cu recompense verificabile (motorul din 2025–2026)

> 💡 **În cuvinte simple.** Un model de **raționament** (sau care „gândește”) își scrie raționamentul înainte de a răspunde, ca un elev care își arată pașii. Este mai lent și mai scump, dar rezolvă corect mai des problemele grele.

Cele mai mari salturi de capacitate din ultimii doi ani vin din RL pe sarcini a căror corectitudine poate fi
**verificată automat**: matematică cu răspunsuri cunoscute, cod care trebuie să treacă teste, sarcini de agent în medii
izolate cu un rezultat măsurabil. Modelul încearcă, primește o recompensă dacă reușește, iar strategiile reușite sunt
întărite.

Asta a produs **modelele de raționament** (modurile de „gândire”). Modelul învață să scrie un lung lanț intern de
gândire înainte de a răspunde: planifică, încearcă, verifică și revine. Mai mulți tokeni de gândire la inferență dau de
obicei răspunsuri mai bune la probleme grele. Aceasta se numește scalarea **calculului la momentul testării**, o a doua
axă de scalare pe lângă dimensiunea modelului.

### 4.6 Evaluarea siguranței și lansarea

*Red-teaming*, evaluări de capacități (cibernetic, biologic, autonomie), fișe de sistem. Apoi punerea la dispoziție
printr-un API sau publicarea ponderilor.

### Tabel recapitulativ

| Etapă | Date | Partea din cost | Ce adaugă |
|---|---|---|---|
| Pre-antrenare | Mii de miliarde de tokeni bruți | Cea mai mare parte | Cunoaștere, limbaj, capacitate brută |
| Antrenare intermediară | Date selectate, lungi, de raționament | Mică spre medie | Calitate, context lung |
| SFT | Exemple de instrucțiuni și conversații | Mică | Urmează instrucțiuni, format de conversație |
| Ajustare după preferințe | Perechi de răspunsuri ordonate | Mică | Comportament util, onest și sigur |
| RL (verificabil) | Sarcini cu rezultate verificabile | Crește rapid | Raționament, programare, abilități de agent |

**Ponderile sunt înghețate după antrenare.** Modelul nu învață din conversațiile dumneavoastră în timp ce rulează.
Funcțiile de „memorie” din produse sunt text stocat și lipit înapoi în context. Cunoștințele au o **dată-limită**, cu
excepția cazului în care produsul adaugă căutare pe web sau documente (vezi RAG în glosar).

---

## 5. Inferența: cum răspunde un model

> 💡 **În cuvinte simple.** **Inferența** înseamnă pur și simplu folosirea modelului: trimiteți o întrebare, iar el produce un răspuns. Fiecare conversație cu ChatGPT este inferență. ***Prompt*-ul** este ce trimiteți; **fereastra de context** este cât text poate ține modelul în vedere deodată, memoria sa de lucru pentru acea conversație.

Rularea unui model antrenat se numește **inferență**. Are două faze.

1. **Pre-umplerea** (*prefill*). Întreaga cerere (instrucțiunile de sistem, istoricul conversației, documentele,
   întrebarea dumneavoastră) este procesată într-o singură trecere paralelă. Este limitată de calcul și rapidă pe token.
   Produce **cache-ul KV**, cheile și valorile fiecărui token din cerere în fiecare strat, ca să nu fie recalculate.
2. **Decodarea** (*decode*). Tokenii sunt generați unul câte unul. Fiecare pas citește din memorie *toate* ponderile
   active pentru a produce un token. Este **limitată de lățimea de bandă a memoriei**, de aceea tokenii de ieșire sunt
   mai lenți și costă de 3–5 ori mai mult decât cei de intrare.

### Eșantionarea

Modelul produce probabilități. Aplicația alege un token:

- **Temperatura** face distribuția mai ascuțită (joasă) sau mai plată (înaltă). 0 este aproape determinist.
- **Top-p / top-k** restrâng eșantionarea la candidații cei mai probabili.
- Aceeași cerere, rulări diferite, rezultate diferite: aceasta este eșantionare, nu o eroare.

### Ce este de fapt o „conversație”

În interiorul modelului nu există stare de sesiune. Fiecare cerere trimite din nou **întreaga conversație** ca tokeni.
Cache-ul KV și **cache-ul de prompturi** din API-uri fac ieftine prefixele repetate. Conversațiile mai lungi costă mai
mult și, de la o anumită lungime, atenția modelului la detaliile de la început scade.

### Unelte și agenți

> 💡 **În cuvinte simple.** Un **agent** este o IA care poate acționa, nu doar vorbi: caută pe web, rulează cod, editează fișiere. Claude Code este un exemplu: citește și modifică cod în locul dumneavoastră.

Modelele sunt antrenate să emită **apeluri de unelte** structurate (de exemplu JSON cu numele unei funcții și
argumentele). Aplicația rulează unealta (căutare, execuție de cod, un *shell*, o bază de date) și pune rezultatul înapoi
în context. Un **agent** este doar această buclă rulând mulți pași, cu un scop. Protocoale precum **MCP** (*Model
Context Protocol*) standardizează felul în care uneltele sunt oferite modelelor.

### Regulă practică pentru viteză (utilă pentru modelele locale)

**Pentru programatori:**

```
max decode speed (tokens/s) ≈ memory bandwidth (GB/s) / bytes of active weights read per token (GB)
```

> 📖 **Aceeași idee, fără cod.** Pentru a scrie fiecare bucată de cuvânt, calculatorul trebuie să citească o dată întregul model din memorie. Deci viteza depinde mai ales de cât de rapidă este memoria în comparație cu cât de mare este modelul: memorie rapidă și model mic dau răspunsuri rapide, memorie lentă și model uriaș dau răspunsuri lente. Este ca un bibliotecar care trebuie să străbată toată biblioteca pentru fiecare cuvânt.

Exemplu: un Mac cu 400 GB/s de memorie unificată care rulează un model de 8B cuantizat de 5 GB ajunge la cel mult
circa 80 de tokeni/s. Cifrele reale sunt mai mici, dar raportul explică de ce lățimea de bandă a memoriei contează mai
mult decât FLOP-urile brute într-o conversație.

---

## 6. Parametrii: ce înseamnă de fapt 8B vs 52B

> 💡 **În cuvinte simple.** **Parametrii** sunt numerele interne pe care modelul le-a învățat, puțin ca puterea legăturilor dintr-un creier. „8B” înseamnă 8 miliarde (B de la *billion*). Gândiți-vă la ei ca la capacitatea cilindrică a unui motor: mai mulți parametri înseamnă de obicei mai multă cunoaștere și abilitate, dar și mai multă memorie, răspunsuri mai lente și cost mai mare.

„B” înseamnă miliarde (*billion*) de parametri. Fiecare parametru este un număr dintr-o matrice de ponderi. Numărul de
parametri este cel mai bun indicator aproximativ al capacității unui model, dar nu spune toată povestea.

### 6.1 Memoria

> 💡 **În cuvinte simple.** Un **GPU** (placă grafică) este cipul care face rapid calculele IA. **VRAM** este memoria proprie a GPU-ului: modelul trebuie să încapă în ea ca să ruleze rapid. **Memoria unificată** (Mac-urile cu Apple Silicon și unele PC-uri noi) este un singur rezervor comun pentru procesor și GPU, așa că încap modele mult mai mari.

Memoria pentru ponderi este simplu **parametri × bytes per parametru**:

| Precizie | Bytes/parametru | Model 8B | Model 52B | Model 400B |
|---|---|---|---|---|
| FP32 (copia principală la antrenare) | 4 | 32 GB | 208 GB | 1,6 TB |
| BF16 / FP16 (standard) | 2 | 16 GB | 104 GB | 800 GB |
| FP8 / INT8 | 1 | 8 GB | 52 GB | 400 GB |
| 4 biți (Q4, NF4, MXFP4) | ~0,55 incl. surplus | ~4,5 GB | ~29 GB | ~220 GB |

Pe lângă ponderi este nevoie de **cache-ul KV**, care crește cu lungimea contextului și cu numărul de utilizatori
simultani:

**Pentru programatori:**

```
KV cache bytes ≈ 2 (K and V) × layers × kv_heads × head_dim × context_tokens × bytes_per_value
```

> 📖 **Aceeași idee, fără cod.** În timp ce scrie, modelul păstrează notițe despre fiecare bucată de cuvânt din conversație, ca să nu refacă acea muncă. Notițele cresc odată cu lungimea conversației, așa că un document foarte lung poate avea nevoie de tot atâta memorie cât modelul însuși.

Pentru un model tipic de 8B (32 de straturi, 8 capete KV, head_dim 128, FP16), aceasta înseamnă circa 128 KB pe token,
deci un context de 32.000 de tokeni are nevoie de circa 4 GB în plus față de ponderi. Contextele lungi pot avea nevoie
de mai multă memorie decât modelul însuși.

**Antrenarea** are nevoie de mult mai mult: ponderile, gradienții și starea optimizatorului (Adam păstrează două numere
suplimentare pe parametru) ajung la circa 16 bytes pe parametru, înainte de activări. Un model de 8B are nevoie de peste
128 GB pentru o ajustare fină completă, de aceea se folosește **LoRA / QLoRA** (antrenarea unor mici matrice adaptoare
peste ponderi înghețate, posibil pe 4 biți).

### 6.2 Ce rulează unde și cât costă

Aceste tabele presupun că **nu dețineți încă nimic** și cumpărați o mașină completă, nouă, funcțională, la preț întreg.
Sunt pentru oricine se întreabă dacă merită să ruleze modele de IA acasă, de exemplu pentru a alimenta un agent precum
OpenClaw, în loc să plătească un abonament. Secțiunea 6.2d răspunde la întrebarea reală: ce câștigați sau ce pierdeți
față de un plan de 20 $ pe lună.

> **Prețuri: prețuri de lansare (de listă) în USD pentru un sistem complet, pentru consecvență.** Prețurile din
> magazine în decembrie 2026 sunt mult mai mari din cauza unei crize mondiale de memorie (DRAM): de exemplu, o placă
> RTX 5090 singură se vinde cu 3.000 până la peste 5.000 $ (preț de lansare 1.999 $), mini PC-urile AMD de 128 GB cu
> 2.500–3.400 $, un DGX Spark cu circa 4.700 $, iar un RTX Pro 6000 cu 12.000–16.000 $. Apple a retras Mac Studio M3
> Ultra de 256 și 512 GB la mijlocul lui 2026; Mac Studio M5 Ultra (septembrie 2026, de la 5.499 $ cu 96 GB) a readus
> varianta de 512 GB în octombrie. Verificați prețurile reale înainte de a cumpăra.

Cum se citesc tabelele:

- **Anul modelului** este când a apărut acea mașină (sau piesele ei principale). Procesoarele PC sunt cu o treaptă sub
  vârful acelui an (circa 80% din cel mai bun), cum cumpără majoritatea oamenilor.
- **Memoria pentru modele** este cea pe care trebuie să o împartă modelul, cache-ul KV și sistemul. „Cel mai mare
  model” presupune cuantizare pe 4 biți (secțiunea 6.3) și lasă circa 20% liber pentru context.
- **$ pe GB** = preț ÷ memoria pentru modele. Este cel mai bun număr unic de „eficiență a prețului” pentru *ce încape*.
- **Viteza** este pentru un singur utilizator, la generarea de text, pe 4 biți. Rezultatele reale sunt circa 55–70% din
  plafonul de lățime de bandă din secțiunea 5. Dens 14B ≈ clasa Qwen 14B. Dens 30B ≈ clasa Qwen 3.8 27B. Dens 70B ≈
  clasa Llama 3.3 70B. MoE 120B ≈ gpt-oss-120b (5B activi), de aceea rulează repede pe memorie lentă (secțiunea 7).
- **Consumul** este sub sarcină. În repaus este mult mai mic (10–60 W pentru o mașină de acasă, 100–200 W pentru un server).

#### 6.2a Laborator acasă: un PC sau Mac pe birou

| Opțiune | Anul modelului | Exemplu de hardware (sistem complet) | Memorie pentru modele (lățime de bandă) | Preț | $ pe GB | Cel mai mare model (4 biți) | Viteză aproximativă (tokeni/s) | Consum, zgomot |
|---|---|---|---|---|---|---|---|---|
| **MacBook Air M2** | 2022 | MacBook Air M2, 16 GB (8 GB era varianta de bază, dar e prea puțin pentru IA locală) | ~11 GB unificată (100 GB/s) | ~$1,399 | ~$125 | ~8B | 8B: ~10–12 | 20–30 W, silențios |
| **MacBook Pro M4** | 2024 | MacBook Pro 14" M4, 32 GB | ~22 GB unificată (120 GB/s) | ~$1,999 | ~$90 | ~14B dens; ~30B MoE cu puțini activi (ex. 30B-A3B) | 8B: ~14; 14B: ~8; 30B-A3B: ~25–35 | 30–40 W, aproape silențios |
| **MacBook Pro M6** | 2026 | MacBook Pro 14" M6, 24 GB | ~16 GB unificată (170 GB/s) | ~$2,199 | ~$135 | ~14B dens; ~30B-A3B MoE (la limită) | 8B: ~20; 14B: ~12 | 30–40 W, aproape silențios |
| **Laptop Windows, 32 GB** | 2025 | Laptop Ryzen AI 7 sau Core Ultra 7, 32 GB | ~20 GB (100–120 GB/s) | ~$1,500 | ~$75 | ~14B dens; ~30B-A3B MoE | 8B: ~12; 14B: ~7 | 30–60 W, silențios |
| **PC de gaming AM4** | 2021 | Ryzen 7 5800X, 16 GB DDR4, RTX 3060 12 GB | 12 GB VRAM (360 GB/s) | ~$1,200 | ~$100 | ~14B | 8B: ~40; 14B: ~22 | ~250 W, se aude |
| **PC de gaming AM5** | 2024 | Ryzen 9 7900X, 32 GB DDR5, RTX 4070 Super 12 GB | 12 GB VRAM (504 GB/s) | ~$1,700 | ~$140 | ~14B | 8B: ~55; 14B: ~35 | ~350 W, se aude |
| **PC de gaming de bază** | 2025 | Ryzen 7 9700X, 32 GB DDR5, RTX 5060 Ti 16 GB | 16 GB VRAM (448 GB/s) | ~$1,300 | ~$80 | ~20B | 8B: ~50; 14B: ~30 | ~300 W, se aude |
| **PC de gaming de top** | 2025 | Ryzen 9 9900X, 64 GB DDR5, RTX 5090 32 GB | 32 GB VRAM (1.792 GB/s) | ~$3,500 | ~$110 | ~45B | 30B: ~60; 70B: nu încape | ~600 W, zgomotos sub sarcină |
| **Mini PC AMD** | 2025 | Ryzen AI Max+ 395, 128 GB (Framework Desktop, GMKtec Evo X2, Corsair AI Workstation 300) | ~110 GB unificată (256 GB/s) | ~$2,000 | ~$18 | ~120B dens; ~200B MoE | 30B: ~8–10; 70B: ~4; MoE 120B: ~30–40 | ~150 W, silențios |
| **Mini PC NVIDIA** | 2025 | DGX Spark (sau versiuni ale partenerilor), 128 GB | ~110 GB unificată (273 GB/s) | $3,999 | ~$36 | ~120B dens; ~200B MoE | 30B: ~10; 70B: ~5; MoE 120B: ~30–40 | ~240 W, silențios. Citește cererile mai repede decât mașina AMD, software NVIDIA (CUDA) complet. |
| **Mac Studio, 128 GB** | 2025 | Mac Studio M4 Max 128 GB | ~100 GB unificată (546 GB/s) | ~$3,500 | ~$35 | ~120B dens; ~200B MoE | 30B: ~25–40; 70B: ~12–18; MoE 120B: ~50+ | ~150 W, aproape silențios |
| **Mini PC AMD mare** | 2026 | Framework Desktop cu Ryzen AI Max+ PRO 495, 192 GB | ~170 GB unificată | $6,799 | ~$40 | ~300B MoE | Viteză pe GB similară cu 395 | ~150 W, silențios |

**Verdict pentru acasă:** laptopurile și PC-urile de gaming obișnuite, vechi sau noi, se opresc la modele de circa
14–20B: bune pentru conversație și sarcini simple, slabe pentru agenți (6.2d). La *capacitate pe dolar*, mini PC-ul AMD
de 128 GB câștigă clar. La *viteză* cu modele mici câștigă un PC de gaming, dar memoria grafică limitează dimensiunea
modelului. Un Mac Studio de 128 GB este cel mai bun compromis general (rapid, silențios), cam la prețul unui DGX Spark.

#### 6.2b Server mic: o mașină într-un dulap sau rack

Primele trei rânduri sunt servere **second-hand**, construite din piese mai vechi de centre de date; restul sunt
**noi**. Împreună arată compromisul: second-hand este mult mai ieftin pe GB, noul este mai rapid, mai silențios pe GB
și are garanție.

| Opțiune | Anul modelului | Exemplu de hardware (sistem complet) | Memorie pentru modele (lățime de bandă) | Preț | $ pe GB | Cel mai mare model (4 biți) | Viteză aproximativă (tokeni/s) | Consum, zgomot |
|---|---|---|---|---|---|---|---|---|
| **EPYC second-hand, doar CPU** | Piese din 2019–2021, cumpărate second-hand | AMD EPYC 7002/7003 (32–64 de nuclee), 8 × 64 GB DDR4 ECC | 512 GB RAM (~150–200 GB/s) | ~$2,500 (second-hand, începutul lui 2025) | ~$5 | ~700B MoE (clasa DeepSeek R1 / V3, GLM-5) | MoE 600B+: ~4–5; cererile lungi se citesc greu | 250–400 W, zgomotos |
| **EPYC second-hand + 1–2 GPU** | Piese din 2019–2021, cumpărate second-hand | Ca mai sus (sau 768 GB – 1 TB RAM) + 1–2 RTX 3090 pentru straturile comune | 512 GB – 1 TB RAM + 24–48 GB VRAM | $4,000–$7,500 | ~$7 | ~700B MoE (512 GB) până la ~1,6T MoE (1 TB, ex. DeepSeek V4 Pro pe 4 biți) | MoE mare: ~8–15; citirea cererilor mult mai rapidă | 500–900 W, zgomotos |
| **4 × RTX 3090** | GPU-uri din 2020 | Stație de lucru sau placă de server, 4 × RTX 3090, 128 GB RAM | 96 GB VRAM (936 GB/s fiecare) | ~$8,000 (4 × $1,499 la lansare + platformă) | ~$85 | ~120B dens; ~150B MoE | 70B: ~15–25; MoE 120B: ~60+; servește câțiva utilizatori deodată | 1,2–1,5 kW, zgomotos, cald; poate necesita circuit separat |
| **Server CPU nou** | 2025 | AMD EPYC 9005 (32–64 de nuclee), 768 GB DDR5 pe 12 canale, fără GPU | ~700 GB RAM (~460 GB/s) | ~$9,000 | ~$13 | ~1T MoE (clasa DeepSeek R1 / V3, GLM-5, Kimi K2) | MoE mare: ~8–12; cererile lungi se citesc greu | 350–500 W, zgomotos |
| **Server CPU nou + GPU** | 2025 | Ca mai sus + 1 × RTX 5090 pentru straturile comune și citirea cererilor | ~700 GB RAM + 32 GB VRAM | ~$11,000 | ~$15 | ~1T MoE | MoE mare: ~12–20; citirea cererilor mult mai rapidă | 700–1.000 W, zgomotos |
| **4 × RTX 5090** | 2025 | Stație de lucru sau placă de server, 4 × RTX 5090, 128 GB RAM | 128 GB VRAM (1.792 GB/s fiecare) | ~$12,000 | ~$95 | ~150B dens; ~200B MoE | 70B: ~30+; MoE 120B: ~100+; servește câțiva utilizatori deodată | ~2,5 kW, zgomotos, cald; necesită circuit separat |
| **1 × RTX Pro 6000 Blackwell** | 2025 | Stație de lucru sau server 2U, 1 × RTX Pro 6000 (96 GB) | 96 GB VRAM (1.792 GB/s) | ~$11,500 | ~$120 | ~120B dens; ~150B MoE | 30B: ~70; 70B: ~30; MoE 120B: ~160 | ~600–800 W, moderat |
| **4 × RTX Pro 6000** | 2025 | Server GPU 4U | 384 GB VRAM | ~$44,000 | ~$115 | ~600B MoE | MoE mare: rapid; servește o echipă mică | 2,5–3 kW, foarte zgomotos; necesită cameră de servere |

**Verdict pentru servere:** un server cu multă RAM, second-hand sau nou, este cea mai ieftină cale de a rula *cele mai
mari* modele deschise, dar încet și zgomotos. Serverele cu GPU sunt rapide, dar costă de 8–20 de ori mai mult pe GB.
Modelele de vârf din 2026, cu 1–3 mii de miliarde de parametri (Kimi K3, DeepSeek V4 Pro), sunt la limita sau dincolo
de limita oricărei mașini individuale.

#### 6.2c Costul de funcționare și comparația cu API-ul

- **Electricitate:** wați × ore × preț pe kWh. Un mini PC de 150 W ocupat 4 ore pe zi consumă circa 18 kWh pe lună,
  circa 4 $ la 0,20 $/kWh. Un server de 400 W pornit non-stop consumă circa 290 kWh pe lună, circa 58 $. Verificați-vă
  propriul tarif.
- **Față de plata pe utilizare (API, secțiunea 9.4):** 5.000 $ cumpără circa 250 de milioane de tokeni de ieșire de la
  un model de vârf la 20 $ pe milion, sau miliarde de tokeni de la un model deschis ieftin precum DeepSeek V4.1 Flash.
  O mașină de acasă care produce 30 de tokeni/s non-stop face circa 78 de milioane de tokeni pe lună.
- **Hardware-ul își pierde valoarea.** După 3–4 ani rulează modelele noi de atunci încet sau deloc, în timp ce un
  abonament vă dă mereu modelul actual.

#### 6.2d Model local vs un abonament de 20 $ pe lună: ce pierdeți

Un plan de 20 $ pe lună (Claude Pro, ChatGPT Plus, Google AI Pro) vă oferă un **model de vârf** (secțiunea 9.2),
răspunsuri rapide, context lung, căutare pe web și unelte, pentru 240 $ pe an. Iată ce vă aduc aceiași bani în hardware.
Coloana „cam la fel de bun ca” este o estimare aproximativă pe baza comparațiilor publice de *benchmark*-uri;
rezultatele reale depind de sarcină.

| Cheltuiți | Cel mai bun model care încape | Cam la fel de bun ca modelele online din | Agenți (OpenClaw și similare) | Cum se simte |
|---|---|---|---|---|
| **20 $ pe lună** (abonament) | Vârful actual (Claude, GPT, Gemini) | Azi | De încredere în sarcini lungi, cu mulți pași | Rapid: de obicei 50–150 de tokeni/s, documente lungi citite în secunde |
| **~1.300–1.600 $** (laptop sau PC de bază) | 8–20B | ~2023 | Nesigur: greșeli dese la apelarea uneltelor, pierde firul sarcinii | Rapid la conversații scurte; se descurcă greu cu texte lungi |
| **~3.500 $** (PC de gaming de top) | ~30B dens | ~mijlocul lui 2024 | Utilizabil pentru sarcini scurte și simple | Rapid, dar contextul e limitat de 32 GB de memorie grafică |
| **~2.000–4.000 $** (AMD, NVIDIA sau Mac de 128 GB) | ~120–200B MoE (ex. gpt-oss-120b, Qwen de mărime medie) | ~sfârșitul lui 2024 – începutul lui 2025 | Funcțional, dar fiecare pas poate dura un minut sau mai mult pentru a citi un context lung de agent (cu excepția Mac-ului, care e mai rapid) | Bun pentru conversație; lent pentru agenți |
| **~9.000–12.000 $** (server) | 600B–1T MoE (clasa DeepSeek, GLM, Kimi K2) | ~6–12 luni în urmă | Capabil, dar lent | 8–20 tokeni/s, zgomotos, consumă energie serioasă |

Ce înseamnă asta în practică:

- **Bani:** chiar și cea mai ieftină mașină utilă costă cât 5–8 ani de plan de 20 $, plus electricitate, și va fi
  depășită în 3–4 ani. Mașinile de 128 GB costă cât 8–17 ani de abonament.
- **Calitate:** ce încape acasă este cu aproximativ **1–2 ani în urma** vârfului. Cele mai bune modele deschise sunt
  doar cu 3–7 luni în urmă (secțiunea 9.1), dar au nevoie de un server.
- **Viteză:** un abonament răspunde în secunde. O mașină de acasă care ține un model decent scrie adesea cu 5–40 de
  tokeni/s și poate avea nevoie de minute ca să citească un document lung.
- **Agenții sunt cazul cel mai greu.** Un agent precum OpenClaw trimite o cerere mare (instrucțiuni, lista de unelte,
  istoric, fișiere) la *fiecare* pas și are nevoie ca modelul să apeleze corect uneltele de multe ori la rând. Exact
  acolo modelele mici greșesc cel mai des și hardware-ul lent dăunează cel mai mult. Modelele mai slabe sunt și mai
  ușor de deturnat prin injectare de prompturi (secțiunea 8), iar un agent are de obicei acces la fișierele și conturile
  dumneavoastră.
- **Limitele planului de 20 $:** are plafoane de utilizare. Folosirea intensă a agenților poate cere un plan superior
  (100–200 $ pe lună) sau acces API cu plata pe utilizare. Chiar și așa, un API pentru un model deschis ieftin
  (secțiunea 9.4) costă de obicei mai puțin decât cumpărarea de hardware.
- **Când merită local:** **confidențialitate** (documentele nu ies niciodată din casă), folosire **offline**,
  **învățare și experimentare**, sarcini mici nelimitate (sortarea, etichetarea, rezumarea fișierelor private) sau ca
  rezervă când serviciul online nu merge. Mulți combină ambele: un abonament pentru munca grea, un model local mic
  pentru sarcini private sau în volum.

### 6.3 Cuantizarea

> 💡 **În cuvinte simple.** **Cuantizarea** este compresie pentru modele, ca salvarea unei fotografii în JPEG în loc de RAW: fișierul devine mult mai mic, iar calitatea scade doar puțin.

Cuantizarea stochează ponderile cu mai puțini biți (8, 6, 5, 4, chiar 2–3) plus factori de scalare pe blocuri.

- **8 biți:** practic fără pierdere de calitate.
- **4 biți:** pierdere mică la majoritatea sarcinilor, punctul optim obișnuit pentru folosirea locală. Unele modele sunt
  acum *antrenate* pentru a rula pe 4 biți (de exemplu MXFP4), ceea ce reduce și mai mult pierderea.
- **Sub 4 biți:** degradare vizibilă, mai ales la raționament, cod și alte limbi decât engleza.
- Regulă practică: **un model mai mare pe 4 biți bate de obicei un model mai mic pe 16 biți** care ocupă aceeași memorie.

Formate comune: GGUF (llama.cpp / Ollama), MLX (Apple Silicon), AWQ / GPTQ (servere cu GPU).

### 6.4 Calitate

Mai mulți parametri înseamnă, în general:

- Mai multe cunoștințe stocate (mai puține fapte inventate pe subiecte rare).
- Raționament în mai mulți pași, respectarea instrucțiunilor și toleranță la cereri dezordonate mai bune.
- Abilități multilingve mai bune.

Dar numărul de parametri este un criteriu slab de comparație *între* familii de modele și ani diferiți. Un model de
8B din 2026, antrenat pe 20 de mii de miliarde de tokeni și cu un RL bun, poate bate un model de 70B din 2023.
Calitatea datelor, numărul de tokeni de antrenare, post-antrenarea și RL contează la fel de mult ca mărimea.
Comparați modelele pe **benchmark-uri și pe propriile sarcini**, nu după numărul de parametri.

Așteptări aproximative astăzi:

- **1 până la 4B:** sarcini pe dispozitiv: clasificare, extragere, completare automată, chat simplu. Slab la fapte.
- **7 până la 14B:** un asistent local capabil pentru rezumate, ciorne și cod simplu. Greșește la raționamentul dificil.
- **25 până la 70B:** utilizare generală solidă. Modelele deschise bune de aici se apropie de modelele comerciale de
  acum 1 până la 2 ani.
- **Sute de miliarde până la mii de miliarde (mai ales MoE):** teritoriul frontierei, deschis și închis.

### 6.5 Cost

- **Calculul la inferență** ≈ **2 × parametrii activi** FLOP per token. Un model dens de 52B costă de aproximativ
  6,5 ori mai mult per token decât un model de 8B și este mai lent.
- **Prețurile API** reflectă acest lucru. Modelele mici costă cenți per milion de tokeni, iar modelele de frontieră
  dolari până la zeci de dolari per milion de tokeni de ieșire (vezi secțiunea 9.4).
- **Găzduirea proprie:** costul este hardware plus curent electric și merită mai ales pentru confidențialitate,
  utilizare offline sau un volum constant foarte mare. Pentru utilizare ocazională, API-urile sunt de obicei mai
  ieftine decât hardware-ul.

### 6.6 Ce putea rula un PC bun de acasă, 2018–2026

Fiecare rând este o **mașină bună și realistă** a anului respectiv, nu una la maximum: procesorul și placa video sunt
cu o treaptă sub modelul de top al anului (aproximativ 80% din cel mai bun), iar memoria este cea pe care o avea de
obicei o astfel de mașină. Memoria RAM a sistemului schimbă puțin ce poate rula un PC, pentru că modelul trebuie să
încapă în memoria plăcii video. „Cel mai mare model” înseamnă cuantizare pe 4 biți cu un context modest, folosind
software-ul de azi (llama.cpp, Ollama, MLX). Înainte de 2023 acest software nu exista și aproape nu existau modele
deschise bune de rulat, așa că primele rânduri descriu ce *putea* încăpea în hardware.

Regula din spatele cifrelor: **memoria utilizabilă ÷ ~0,55 octeți per parametru**, păstrând liber aproximativ 20%
pentru cache-ul KV. **Viteza** vine din lățimea de bandă a memoriei (secțiunea 5): pentru un model de 8B pe 4 biți
(~5 GB), împărțiți lățimea de bandă la 5 pentru un plafon în tokeni pe secundă. Modelele de top ale fiecărui an
sunt în paranteze, ca referință.

**Buget: aproximativ $2,000 per mașină.** Costul este o estimare aproximativă a întregului calculator la prețurile de
lansare din acel an (procesor, placă de bază, memorie, placă video, sursă, carcasă și SSD; fără monitor). Acolo unde
o mașină depășea $2,000, procesorul sau memoria au coborât încă o treaptă; placa video a fost păstrată, pentru că ea
decide ce modele încap.

| An | CPU și RAM de sistem | GPU (VRAM, lățime de bandă) | Cost total estimat | Cel mai mare model (4 biți) | Modele deschise ale vremii |
|---|---|---|---|---|---|
| **2018** | Core i7-8700K sau Ryzen 7 2700X (top: Core i9-9900K); 8 GB DDR4 | RTX 2080 (8 GB, 448 GB/s) (top: 2080 Ti, 11 GB) | ~$1,550 | ~8 până la 10B | GPT-2 (1,5B, 2019), BERT. Încă nimic capabil de chat. |
| **2020** | Ryzen 7 5800X (top: Ryzen 9 5950X); 16 GB DDR4 | RTX 3080 (10 GB, 760 GB/s) (top: 3090, 24 GB) | ~$1,650 | ~13B | GPT-J 6B (2021), GPT-NeoX 20B (2022). Doar modele de bază brute. |
| **2022** | Core i5-13600K (încă o treaptă mai jos, pentru a rămâne în buget; top: Ryzen 9 7950X); 16 GB DDR5 | RTX 4080 (16 GB, 717 GB/s) (top: 4090, 24 GB) | ~$1,990 | ~20B | LLaMA 1 a scăpat public și llama.cpp a apărut la începutul lui 2023: începe IA locală. |
| **2022** (Mac) | Mac Studio M1 Max, 32 GB unificată (400 GB/s), cea mai mică opțiune M1 Max (top: M1 Ultra, 128 GB) | Același cip | $1,999 | ~30B (la limită) | La fel ca mai sus; memoria unificată Apple permite GPU-ului să folosească cea mai mare parte din RAM. |
| **2023** | Mac Studio M2 Max, 32 GB unificată (400 GB/s) (top: M2 Ultra, 192 GB); sau un PC cu Ryzen 7 7700, 16 GB și RTX 4070 Ti (12 GB, 504 GB/s) | | Mac $1,999; PC ~$1,650 | ~30B (la limită) pe Mac; ~14B pe PC | Llama 2, Mistral 7B, Mixtral 8x7B (primul MoE deschis popular). Chat local utilizabil. |
| **2024** | Ryzen 7 7800X3D (top: Ryzen 9 7950X3D); 16 GB DDR5 | RTX 4080 Super (16 GB, 736 GB/s) (top: 4090) | ~$1,950 | ~20B | Llama 3 / 3.1 (8B, 70B, 405B), Qwen 2.5, Gemma 2. Un model local de 70B se apropie de GPT-4 original, dar nu încape aici. |
| **2025** | Ryzen 7 9700X (încă o treaptă mai jos, pentru a rămâne în buget; top: Ryzen 9 9950X3D); 32 GB DDR5 | RTX 5080 (16 GB, 960 GB/s) (top: 5090, 32 GB) | ~$1,900 | ~20B | DeepSeek V3 / R1 (671B MoE, raționament deschis), Qwen 3, gpt-oss-120b / 20b. gpt-oss-20b încape. |
| **2025** (unificată) | AMD Ryzen AI Max+ 395 cu 64 GB (~256 GB/s) sau Mac mini M4 Pro cu 48 GB (273 GB/s) (top: 128 GB, sau M3 Ultra cu 512 GB) | Același cip | AMD ~$1,600; Mac ~$1,800 | ~70B dens (la limită) pe AMD; ~50B pe Mac | Modelele MoE de mărime medie, ca Qwen3 30B-A3B, rulează bine. |
| **2026** | Ryzen 7 9700X sau Core Ultra 7 265K; 32 GB DDR5 | RTX 5080 (16 GB) (top: 5090) | ~$1,900 (prețul pieței: ~$2,500+ în criza memoriei) | ~20B | Qwen 3.8 / 4 mărimi mici și medii, gpt-oss, Gemma 4, Mistral Small 4. |
| **2026** (unificată) | AMD Ryzen AI Max+ 395 cu 128 GB, acum „cutia IA” obișnuită (top: Ryzen AI Max+ PRO 495 cu 192 GB, sau Mac Studio M5 Ultra până la 512 GB) | Același cip | ~$2,000 (prețul pieței: $2,500 până la $3,400) | ~120B dens; ~200B MoE (de ex. gpt-oss-120b) | Vârfurile de gamă de 1 până la 3T (Kimi K3, DeepSeek V4 Pro) nu încap în niciun PC sau Mac de acasă (vezi 6.2b pentru servere). |

Ce arată tabelul:

- **Memoria plăcii video, nu procesorul, este gâtul de sticlă.** O placă de gaming realistă a trecut de la 8 GB (2018)
  la doar 16 GB (2026): dublu în opt ani. Majoritatea PC-urilor bune de acasă se opresc încă la modele de
  aproximativ 20B. Procesoarele contează puțin pentru LLM-urile locale, cu excepția unei rezerve lente.
- **Memoria unificată a schimbat jocul.** Apple Silicon (din 2022) și apoi AMD Strix Halo și NVIDIA DGX Spark (2025)
  permit GPU-ului să folosească cea mai mare parte a memoriei sistemului, astfel că o cutie de preț mediu cu 64 până
  la 128 GB găzduiește modele de 3 până la 6 ori mai mari decât un PC de gaming. GPU-urile dedicate sunt mai rapide
  per token; mașinile cu memorie unificată încap modele mult mai mari. Modelele MoE (secțiunea 7) se potrivesc
  deosebit de bine memoriei unificate, pentru că la fiecare token se citesc doar experții activi.
- **Software-ul și modelele s-au îmbunătățit mai mult decât hardware-ul.** Un RTX 3080 din 2020 rulează modelele de
  azi de 8 până la 12B, care bat GPT-3.5, modelul cu care s-a lansat ChatGPT în 2022. Aceeași placă putea rula doar
  modele de bază slabe când a fost lansată.
- **Modelele deschise de frontieră au depășit casa.** Doar un Mac la maximum (512 GB, aproximativ $10,000) a găzduit
  vreodată cel mai bun model deschis, în 2025. Vârfurile de gamă din 2026, cu peste 1T de parametri, au nevoie de
  câteva sute de GB chiar și pe 4 biți, așa că rulează acasă doar în versiuni reduse („distilate” sau frați mai mici).

---

## 7. Amestec de experți (MoE)

> 💡 **În cuvinte simple.** Un model **Mixture of Experts** (amestec de experți) este ca o firmă mare cu mulți specialiști, dintre care doar câțiva lucrează la fiecare sarcină. Știe multe (mărime *totală* mare), dar fiecare răspuns costă doar efortul celor câțiva specialiști folosiți (mărime *activă* mică).

Majoritatea modelelor mari lansate din 2024 încoace, deschise și închise, sunt modele **MoE**. În loc de un singur bloc
feed-forward mare pe strat, un strat MoE are mulți **experți** mai mici (de exemplu 64 până la 384), iar un mic
**router** alege câțiva dintre ei (de exemplu 2 până la 8) pentru fiecare token.

**Pentru programatori:**

```
token vector -> router -> top-k experts (e.g. 8 of 256) -> weighted sum of their outputs
```

> 📖 **Aceeași idee, fără cod.** Fiecare bucată de cuvânt ajunge la o recepționeră (routerul), care o trimite celor câțiva specialiști cei mai potriviți, de exemplu 8 din 256. Răspunsurile lor sunt combinate. Ceilalți 248 stau degeaba pentru acea bucată de cuvânt, de aceea modelul este rapid pentru mărimea lui.

De aceea modelele MoE sunt descrise prin două numere, de exemplu **„1T total / 32B activi”** sau **„35B-A3B”**:

| | Parametri totali | Parametri activi (per token) |
|---|---|---|
| Determină | **Memoria** necesară (toți experții trebuie încărcați) | **Calculul și viteza** per token |
| Corespunde | Capacității de cunoaștere | Costului fiecărui token |

Consecințe:

- Un model MoE cu 300B total / 15B activi are capacitatea de cunoaștere a unui model mare, dar **rulează cam cu
  viteza și costul unui model dens de 15B**, *dacă* puteți încăpea toți cei 300B în memorie.
- Asta face MoE excelent pentru furnizori (ieftin per token la scară mare) și bun pentru mașini cu multă memorie
  relativ lentă (Mac-uri cu memorie unificată mare). Este mai dificil pe GPU-urile de consum cu VRAM puțin.
- Calitatea este de obicei undeva între un model dens de mărimea activă și unul de mărimea totală. O estimare
  aproximativă comună este media geometrică: √(total × activi).
- Experții nu sunt subiecte ordonate („expertul de franceză”). Rutarea este învățată și se face mai ales la nivel
  de token.

Modelele **dense** (toți parametrii folosiți pentru fiecare token) sunt încă obișnuite la mărimi mici (1B până la
32B), unde simplitatea și eficiența memoriei contează mai mult.

---

## 8. Limite, moduri de eșec și unghiul de securitate

> 💡 **În cuvinte simple.** O **halucinație** este atunci când IA afirmă ceva fals cu încredere, pentru că produce text plauzibil, nu fapte verificate. **Prompt injection** (injecția de instrucțiuni) înseamnă instrucțiuni ascunse într-o pagină web, un e-mail sau un document, care păcălesc o IA să facă ceva ce nu ați cerut: versiunea IA a phishingului.

- **Halucinație:** modelul produce text plauzibil, nu fapte verificate. Ancorarea (căutare, documente, citări) și
  modurile de raționament o reduc, dar nu o elimină. Verificați orice lucru important.
- **Data-limită a cunoștințelor:** greutățile se opresc la o dată. Fără unelte, modelul nu știe evenimentele mai noi.
- **Limitele contextului:** chiar și cu ferestre de 1M de tokeni, memorarea și raționamentul se degradează la intrări
  foarte lungi.
- **Nedeterminism:** eșantionarea și gruparea cererilor fac ca rezultatele să varieze de la o rulare la alta.
- **Prompt injection:** modelul nu poate deosebi în mod fiabil instrucțiunile de date. Textul dintr-o pagină web, un
  e-mail sau un fișier poate deturna un agent care are unelte. Acesta este principalul risc de securitate al IA
  agentice. Dați agenților privilegiile minime și cereți confirmare umană pentru acțiunile ireversibile.
- **Tratarea datelor:** tot ce trimiteți unui API părăsește calculatorul dumneavoastră. Verificați politicile
  furnizorului privind păstrarea datelor și antrenarea. Un model local cu greutăți deschise păstrează datele pe
  hardware-ul dumneavoastră.
- **Lanțul de aprovizionare:** greutățile descărcate sunt date, dar unele formate (vechile `.bin` / `.pt` bazate pe
  pickle) pot executa cod la încărcare. Preferați **safetensors** sau GGUF de la editori cunoscuți.

---

## 9. Instantaneu al pieței (decembrie 2026)

> **Ultima actualizare: 6 decembrie 2026.** Numele modelelor, prețurile și clasamentele se schimbă lunar. Tratați
> totul de aici ca pe un instantaneu datat; versiunea în engleză este actualizată prima.

### 9.1 Imaginea de ansamblu

> 💡 **În cuvinte simple.** Un model **închis** poate fi folosit doar prin aplicația sau serviciul online plătit al producătorului; nu primiți niciodată modelul în sine (ChatGPT, Claude, Gemini). Un model **cu greutăți deschise** este publicat ca fișier pe care oricine îl poate descărca și rula pe propriul calculator (DeepSeek, Qwen, Mistral). Un **API** este modul în care programele vorbesc cu un serviciu online; dezvoltatorii plătesc per token.

- **Două tabere.** Modelele *închise (comerciale)* sunt accesibile doar printr-un API sau o aplicație: greutățile
  rămân private. Modelele *cu greutăți deschise* publică greutățile pentru descărcare și găzduire proprie. „Open
  source” este de obicei un termen impropriu: datele și codul de antrenare sunt rareori publicate, iar licențele
  variază de la complet permisive (MIT, Apache 2.0) la restrictive (praguri de venit, atribuire, interdicții de
  utilizare).
- **Decalaj:** cele mai bune modele cu greutăți deschise sunt în urma frontierei închise cu aproximativ **3 până la 7
  luni** pe indicii agregați (Epoch AI, Artificial Analysis). Este suficient de aproape încât, pentru multe sarcini de
  zi cu zi, modelele deschise sunt destul de bune la o fracțiune din preț.
- **Geografie:** frontiera închisă este americană (Anthropic, OpenAI, Google, xAI). Frontiera cu greutăți deschise
  este în mare parte **chineză** (Moonshot/Kimi, DeepSeek, Alibaba/Qwen, Z.ai/GLM, MiniMax, Xiaomi), cu Mistral
  (Franța), Meta, NVIDIA, Google (Gemma) și OpenAI (gpt-oss) ca furnizori occidentali cu greutăți deschise.
- **Tendințe tehnice în 2026:** aproape orice model mare este MoE; contextul de 1M de tokeni este obișnuit la vârf;
  modurile de raționament („gândire”) sunt standard; programarea agentică și utilizarea calculatorului sunt
  principalul câmp de luptă; familiile de modele vin pe niveluri (un vârf de gamă mare plus variante rapide, mai
  ieftine).

### 9.2 Modele comerciale (închise)

| Furnizor | Familia de vârf actuală (dec. 2026) | Note |
|---|---|---|
| **Anthropic** (Claude) | Claude Fable 5.2 (nov. 2026), Opus 5.5, Sonnet 5.5, Haiku 5.5 | Fable 5.2 conducea indicele Artificial Analysis la începutul lui decembrie. Puternic la programare și agenți. Cea mai mare parte din cheltuielile API ale companiilor. |
| **OpenAI** (GPT, ChatGPT) | GPT-6.2 Astra și Sol (nov. 2026), GPT-6.1 Terra | Cea mai mare bază de utilizatori obișnuiți (ChatGPT). Publică și gpt-oss, cu greutăți deschise. |
| **Google** (Gemini) | Gemini 4 Neon, Hydrogen, Carbon (oct.–nov. 2026), Gemini 4 Live | Integrare profundă cu Android, Workspace și Search. Și Gemma 4, cu greutăți deschise. |
| **xAI** (Grok) | Grok 4.7 (sept. 2026) | Inclus cu X. |
| **Alții** | Amazon (Ergo 1.0, dec. 2026), Meta (linia închisă Muse Spark), Microsoft (MAI) | Furnizorii de cloud revând și modelele de mai sus (AWS Bedrock, Google Vertex, Azure). |

De ce să alegeți închis: cea mai bună calitate la sarcinile cele mai grele, niciun hardware de administrat, aplicații
și unelte finisate, contracte pentru companii (fără antrenare pe datele dumneavoastră, conformitate).

### 9.3 Modele cu greutăți deschise

| Model (furnizor, țară) | Mărime (total / activi) | Licență | Note |
|---|---|---|---|
| **Kimi K3 / K3.1 Pro** (Moonshot, CN) | ~2,8T MoE (K3) | Licență Kimi proprie | Cel mai bun model deschis pe indicii agregați; greutățile K3.1 Pro publicate pe 4 nov. |
| **DeepSeek V4 Pro / V4.1 Flash** (DeepSeek, CN) | 1,6T / 49B; Flash ~284 până la 304B / 13B | MIT | API-uri foarte ieftine; licență permisivă. |
| **Qwen 3.8 / Qwen4** (Alibaba, CN) | Până la 2,4T / 95B; și 27B dens și 35B-A3B (4 dec.) | Apache 2.0 (majoritatea mărimilor) | Cea mai largă gamă de mărimi; alegerea implicită pentru uz local. Qwen4-Max de top este doar prin API. |
| **GLM-5.2 / 5.3** (Z.ai, CN) | 744B / 40B; 5.3-Flash 320B / 18B | MIT | Puternic la programare. Statutul de greutăți deschise al GLM-5.4 (2 dec.) neconfirmat. |
| **Muse Spark Open** (Meta, US) | 816B / 42B | Muse Model License (restrictivă) | Oct. 2026. Revenirea Meta la greutăți deschise după ce a înlocuit Llama cu linia închisă Muse. |
| **Mistral Large 4 / Small 4** (Mistral, FR) | Large 3 avea 675B / 41B; Small 4 119B / 6,5B | Apache 2.0 | Opțiunea europeană; greutăți pentru Large 4 din 29 oct. |
| **Nemotron 3 Ultra** (NVIDIA, US) | 550B / 55B | Licența de model deschis NVIDIA | Publică și datele și rețetele de antrenare, neobișnuit de deschis. |
| **gpt-oss-120b / 20b** (OpenAI, US) | 117B / 5B; 21B / 4B | Apache 2.0 | Aug. 2025, încă popular pentru uz local (20b rulează pe o mașină cu 16 GB). |
| **Gemma 4** (Google, US) | Mărimi dense mici (de ex. 12B) | Licența Gemma | Modele mici bune pentru laptopuri și telefoane. |

De ce să alegeți deschis: confidențialitate (datele nu părăsesc niciodată calculatorul), utilizare offline, fără
dependență de un furnizor, ajustare fină pe propriile date și prețuri per token mult mai mici la găzduitori terți
(adesea de 5 până la 30 de ori mai ieftine). Costuri: aveți nevoie de hardware sau de un găzduitor și sunteți cu
câteva luni în urma frontierei.

### 9.4 Prețuri (prețuri de listă API, USD per milion de tokeni, intrare / ieșire)

| Model | Preț | Tip |
|---|---|---|
| GPT-6.2 Astra | $8 / $40 | Închis |
| Claude Opus 5.5 | $4 / $20 | Închis |
| Gemini 4 Neon | $3 / $15 | Închis |
| GPT-6.2 Sol | $2 / $10 | Închis |
| Kimi K3.1 Pro | ~$2 / $10 (raportat) | Greutăți deschise |
| Mistral Large 4 | $0.70 / $2.10 | Greutăți deschise |
| DeepSeek V4.1 Flash | $0.15 până la 0.30 / $0.60 până la 1.20 (în afara orelor de vârf / la vârf) | Greutăți deschise |

Aplicațiile pentru public (ChatGPT, Claude, Gemini) folosesc în schimb abonamente, de obicei aproximativ $20/lună
pentru nivelul standard și $100 până la $250/lună pentru nivelurile de utilizare intensă.

### 9.5 Partea de afaceri

- **Anthropic:** evaluată la $965 de miliarde (runda din mai 2026). A depus un formular S-1 pentru listarea la bursă
  (modificat pe 2 noiembrie 2026): venituri de $17,0 miliarde în trimestrul 3 din 2026. Conduce cheltuielile
  companiilor pe API (estimări de la aproximativ 40% la 65%, în funcție de sondaj și de măsură).
- **OpenAI:** a raportat o finanțare de $11 miliarde la o evaluare de aproximativ $1,25 mii de miliarde (nov. 2026).
  Venit anualizat de aproximativ $50 de miliarde, mai ales din abonamentele ChatGPT; încă cu pierderi mari.
- **Google, Meta, Microsoft, Amazon** finanțează IA din profiturile existente și cheltuiesc împreună sute de miliarde
  pe an pe centre de date. **NVIDIA** rămâne principalul furnizor de hardware pentru antrenare.
- **Laboratoarele chineze** concurează mai ales prin greutăți deschise și prețuri mici, în ciuda limitelor impuse de
  SUA la exportul celor mai bune GPU-uri.
- Notă: cifrele de venit nu sunt comparabile unu la unu (Anthropic raportează revânzarea prin cloud în brut, OpenAI în
  net).

### 9.6 Concluzii practice pentru această casă

- Pentru munca grea (programare, analiză, documente lungi): un model închis de frontieră, prin aplicația sau API-ul
  lui, dă încă cel mai bun rezultat per minut din timpul dumneavoastră.
- Pentru materiale private (documente pe care nu le-ați încărca pe internet) sau utilizare offline: rulați local, pe
  Mac, un model cu greutăți deschise. Unelte open source: **llama.cpp**, **Ollama**, **MLX** (Apple Silicon) și
  **Open WebUI** ca interfață de chat. Începeți cu un model Qwen sau gpt-oss care încape în aproximativ jumătate din
  RAM pe 4 biți.
- Licențele contează dacă construiți ceva comercial pe un model deschis: MIT și Apache 2.0 sunt simple, în timp ce
  licențele Meta, Kimi și Gemma au condiții.

### Surse pentru acest instantaneu

- Datele de lansare ale modelelor: [Opper model release tracker](https://opper.ai/model-releases), [LLM Stats updates](https://llm-stats.com/llm-updates)
- Decalajul dintre deschis și închis, și prețuri: [shattered.io, 5 dec. 2026](https://shattered.io/open-weight-vs-closed-ai-models-27x-cheaper-input-gap-3-to-7-months-dec-5/)
- Mărimi și licențe ale modelelor deschise: [Kingy AI shortlist](https://kingy.ai/news/best-open-weight-ai-models-in-2026-glm-5-2-vs-deepseek-v4-vs-kimi-k2-6-vs-qwen-vs-mistral/), [The New Stack despre Muse Spark Open](https://thenewstack.io/meta-muse-spark-open/)
- Venituri și evaluări: [Crypto Briefing](https://cryptobriefing.com/openai-revenue-stalls-anthropic-enterprise-share/), [FourWeekMBA](https://fourweekmba.com/ai-openai-anthropic-both-near-1-25t-only-one-files-revenue/), [SiliconANGLE, 6 nov. 2026](https://siliconangle.com/2026/11/06/openai-reportedly-raises-11b-in-new-funding-at-1-25t-valuation/), [Al Jazeera, 29 mai 2026](https://www.aljazeera.com/economy/2026/5/29/anthropic-soars-to-965bn-valuation-leapfrogging-openai)
- Prețuri hardware (6.2): [Digital Applied buyer guide, iun. 2026](https://www.digitalapplied.com/blog/best-hardware-run-local-ai-models-2026-price-brackets-guide), [Compute Market despre criza DRAM](https://www.compute-market.com/blog/dram-shortage-2026-gpu-prices-what-to-buy), [OpenClaw DC despre servere EPYC folosite, aug. 2026](https://openclawdc.com/blog/epyc-server-cpu-inference-moe/), [Tom's Hardware despre prețurile Strix Halo](https://www.tomshardware.com/desktops/mini-pcs/corsairs-strix-halo-ai-workstation-300-gets-even-more-expensive-amid-the-rampocalypse-ryzen-ai-max-395-flagship-now-sits-at-usd3-399), [Phoronix despre Framework Desktop cu Ryzen AI Max+ PRO 495](https://www.phoronix.com/news/Framework-Desktop-Gorgon-Halo)
- Clasamente de verificat la actualizare: [Artificial Analysis](https://artificialanalysis.ai), [LMArena](https://lmarena.ai), [Epoch AI](https://epoch.ai)

---

## 10. Glosar

| Termen | Sens |
|---|---|
| **Parametri activi** | Într-un model MoE, parametrii folosiți efectiv per token. Determină viteza și costul. |
| **Agent** | Un LLM într-o buclă, care apelează unelte pentru a atinge un scop în mai mulți pași. |
| **Model de bază** | Un model pre-antrenat înainte de ajustarea după instrucțiuni; o completare automată, nu un asistent. |
| **Fereastră de context** | Numărul maxim de tokeni (cerere + răspuns) pe care modelul îi poate lua în calcul într-o cerere. |
| **Distilare** | Antrenarea unui model mai mic să imite răspunsurile unuia mai mare. |
| **Embedding** | Vectorul care reprezintă un token (sau un text întreg, pentru căutare). |
| **Fine-tuning / LoRA** | Antrenare suplimentară pe date specifice; LoRA antrenează doar adaptoare mici. |
| **Halucinație** | Un răspuns sigur pe sine, plauzibil și fals. |
| **Inferență** | Rularea unui model antrenat pentru a produce un răspuns. |
| **Cache KV** | Cheile și valorile stocate ale tokenilor anteriori, ca să nu fie recalculate la fiecare pas. |
| **MCP** | Model Context Protocol, un standard deschis pentru conectarea uneltelor și datelor la modele. |
| **MoE** | Mixture of Experts (amestec de experți): multe sub-rețele, doar câteva folosite per token. |
| **Greutăți deschise** | Greutăți descărcabile; nu neapărat open source (datele și codul sunt adesea reținute). |
| **Parametri (greutăți)** | Numerele învățate din interiorul modelului. „8B” = 8 miliarde. |
| **Cuantizare** | Stocarea greutăților pe mai puțini biți pentru a economisi memorie, cu o oarecare pierdere de calitate. |
| **RAG** | Retrieval-Augmented Generation: căutare în documentele dumneavoastră și lipirea părților relevante în cerere. |
| **Model de raționament** | Un model antrenat (cu RL) să gândească pas cu pas în tokeni ascunși înainte de a răspunde. |
| **RLHF / DPO** | Antrenare pe preferințele oamenilor între răspunsuri. |
| **Prompt de sistem** | Instrucțiuni puse înaintea conversației de aplicație sau de dezvoltator. |
| **Temperatură** | Gradul de aleatoriu al eșantionării. |
| **Token** | Unitatea de text pe care modelul o citește și o scrie, aproximativ 4 caractere de engleză. |

---

## 11. Lecturi suplimentare: oameni, articole, podcasturi și cărți

> 💡 **În cuvinte simple.** O listă de pornire pentru a merge mai departe, aleasă pentru a arăta **puncte de vedere
> diferite**: constructori, sceptici, cercetători în siguranță, economiști și scriitori. Nimeni de pe listă nu are
> mereu dreptate, iar mulți dintre ei nu sunt de acord unii cu alții în public. Acest dezacord este partea cea mai
> utilă.

Titlurile cărților, articolelor și podcasturilor rămân în original (cele mai multe există doar în engleză).

### 11.1 Oameni de urmărit

| Persoană | Domeniu și perspectivă | De unde să începeți |
|---|---|---|
| **Andrej Karpathy** | Constructor (fost OpenAI, fost Tesla). Cel mai bun profesor despre cum funcționează LLM-urile, de la zero. | [YouTube: „Intro to Large Language Models” și „Zero to Hero”](https://www.youtube.com/@AndrejKarpathy) |
| **Geoffrey Hinton** | Pionier al rețelelor neuronale (Premiul Nobel pentru Fizică 2024). Acum avertizează asupra riscurilor. | Interviuri și prelegeri; [prelegerea Nobel](https://www.nobelprize.org/prizes/physics/2024/hinton/lecture/) |
| **Yann LeCun** | Pionier (Premiul Turing 2018). Susține că LLM-urile singure *nu* vor atinge inteligența de nivel uman. | Prezentări despre „world models”; [X / Threads @ylecun](https://x.com/ylecun) |
| **Yoshua Bengio** | Pionier (Premiul Turing 2018). Conduce lucrări internaționale despre siguranța IA. | [yoshuabengio.org](https://yoshuabengio.org) |
| **Fei-Fei Li** | Vedere artificială (ImageNet). IA centrată pe om. | Cartea *The Worlds I See* (2023) |
| **Demis Hassabis** | Fondatorul DeepMind (Premiul Nobel pentru Chimie 2024 pentru AlphaFold). IA pentru știință. | Interviuri; documentarul *The Thinking Game* |
| **Chris Olah** | Interpretabilitate: privim în interiorul modelelor pentru a vedea ce calculează. | [transformer-circuits.pub](https://transformer-circuits.pub) |
| **Melanie Mitchell** | Cercetătoare în sisteme complexe. Prudentă, sceptică față de „înțelegere” și benchmark-uri. | Cartea *Artificial Intelligence: A Guide for Thinking Humans*; [Substack](https://aiguide.substack.com) |
| **Gary Marcus** | Cercetător în științe cognitive. Principalul critic al exagerărilor și al fiabilității LLM-urilor. | [garymarcus.substack.com](https://garymarcus.substack.com) |
| **Emily M. Bender** | Lingvistă. Coautoare a „Stochastic Parrots”; susține că LLM-urile modelează forma, nu sensul. | Cartea *The AI Con* (2025, cu Alex Hanna) |
| **Arvind Narayanan și Sayash Kapoor** | Princeton. Separă ce poate face IA de ce se vinde. | Cartea și newsletterul [*AI Snake Oil*](https://www.aisnakeoil.com) |
| **Ethan Mollick** | Wharton. Utilizarea practică a IA la muncă și în educație. | Cartea *Co-Intelligence*; [One Useful Thing](https://www.oneusefulthing.org) |
| **Stuart Russell** | Berkeley; coautor al manualului standard de IA. Problema controlului. | Cartea *Human Compatible* |
| **Simon Willison** | Dezvoltator independent. Teste practice și cele mai bune texte despre prompt injection. | [simonwillison.net](https://simonwillison.net) |
| **Sebastian Raschka** | Cercetător și profesor. Rezumate tehnice clare ale modelelor noi. | [Ahead of AI](https://magazine.sebastianraschka.com); cartea *Build a Large Language Model (From Scratch)* |
| **Kate Crawford** | Cercetătoare a costului material și politic al IA (muncă, energie, date). | Cartea *Atlas of AI* |

### 11.2 Articole care au modelat domeniul

Cele mai multe se pot citi gratuit. Cele tehnice sunt dificile; rezumatele și introducerile lor sunt accesibile.

| An | Articol | De ce contează |
|---|---|---|
| 1950 | Alan Turing, ["Computing Machinery and Intelligence"](https://doi.org/10.1093/mind/LIX.236.433) | Întreabă „Pot mașinile să gândească?” și propune jocul imitației (testul Turing). Foarte ușor de citit. |
| 1980 | John Searle, ["Minds, Brains, and Programs"](https://doi.org/10.1017/S0140525X00005756) | „Camera chinezească”: a urma reguli pentru simboluri nu înseamnă a înțelege. Argumentul clasic din spatele lui „de ce nu este inteligentă”. |
| 1986 | Rumelhart, Hinton și Williams, ["Learning representations by back-propagating errors"](https://doi.org/10.1038/323533a0) | Retropropagarea: cum învață rețelele neuronale. |
| 2012 | Krizhevsky, Sutskever și Hinton, "ImageNet Classification with Deep Convolutional Neural Networks" (AlexNet) | Momentul în care învățarea profundă a depășit orice altă metodă. |
| 2017 | Vaswani et al., ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) | Transformerul (secțiunea 3). |
| 2019 | Richard Sutton, ["The Bitter Lesson"](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) | Eseu scurt: metodele care cresc odată cu puterea de calcul bat ingeniozitatea umană. Provocator. |
| 2019 | François Chollet, ["On the Measure of Intelligence"](https://arxiv.org/abs/1911.01547) | Definește inteligența ca eficiență în învățarea de abilități noi, nu ca abilitate stocată. Cea mai bună contrapondere la exagerările din jurul benchmark-urilor. |
| 2020 | Kaplan et al., ["Scaling Laws for Neural Language Models"](https://arxiv.org/abs/2001.08361) | De ce modelele mai mari devin previzibil mai bune. |
| 2020 | Brown et al., ["Language Models are Few-Shot Learners"](https://arxiv.org/abs/2005.14165) (GPT-3) | Doar scara a produs abilități surprinzătoare. |
| 2021 | Bender, Gebru et al., ["On the Dangers of Stochastic Parrots"](https://doi.org/10.1145/3442188.3445922) | Viziunea critică: cost, prejudecăți și text fluent fără sens. |
| 2022 | Ouyang et al., ["Training language models to follow instructions with human feedback"](https://arxiv.org/abs/2203.02155) (InstructGPT) | Rețeta RLHF din spatele ChatGPT (secțiunea 4.4). |
| 2022 | Bai et al., ["Constitutional AI"](https://arxiv.org/abs/2212.08073) | Antrenarea comportamentului pe baza unor principii scrise, nu doar a evaluărilor umane. |
| 2025 | DeepSeek-AI, ["DeepSeek-R1"](https://arxiv.org/abs/2501.12948) | Rețetă deschisă pentru raționament prin învățare prin întărire (secțiunea 4.5). |

### 11.3 Podcasturi și video

| Podcast | Gazdă | De ce |
|---|---|---|
| [**Hidden Forces**](https://podcasts.apple.com/podcast/id1205359334) | Demetri Kofinas | Forțele din spatele piețelor, tehnologiei, politicii și societății. Interviuri lungi care pun IA în contextul ei economic și politic. |
| [**Dwarkesh Podcast**](https://www.dwarkesh.com) | Dwarkesh Patel | Interviuri profunde și bine pregătite cu lideri de laboratoare și cercetători. |
| [**Machine Learning Street Talk**](https://www.youtube.com/@MachineLearningStreetTalk) | Tim Scarfe | Tehnic și filozofic; mulți sceptici și teoreticieni. |
| [**Latent Space**](https://www.latent.space) | swyx și Alessio Fanelli | Pentru constructori și ingineri: ce funcționează acum. |
| [**Hard Fork**](https://www.nytimes.com/column/hard-fork) | Kevin Roose și Casey Newton | Știri tech săptămânale, ușor de ascultat. |
| [**Your Undivided Attention**](https://www.humanetech.com/podcast) | Center for Humane Technology | Latura socială și etică a tehnologiei și a IA. |
| [**Lex Fridman Podcast**](https://lexfridman.com/podcast) | Lex Fridman | Conversații foarte lungi cu mulți dintre oamenii de mai sus. |
| [**3Blue1Brown: Neural networks**](https://www.3blue1brown.com/topics/neural-networks) | Grant Sanderson | Cea mai bună explicație vizuală a rețelelor neuronale și a transformerelor. |

### 11.4 Cărți interesante, inclusiv ficțiune

| Carte | De ce merită citită în contextul IA |
|---|---|
| George Orwell, [*1984*](https://ro.wikipedia.org/wiki/1984_(roman)) (1949) | Supraveghere, controlul informației și al limbii înseși. Mai actual când mașinile pot urmări, scrie și rescrie la scară mare. Domeniu public în UE din 2021: [text gratuit (în engleză) la Project Gutenberg Australia](https://gutenberg.net.au/ebooks01/0100021.txt). |
| Aldous Huxley, [*Minunata lume nouă*](https://ro.wikipedia.org/wiki/Minunata_lume_nou%C4%83) (1932) | Avertismentul opus lui *1984*: control prin confort și distragere, nu prin frică. |
| Isaac Asimov, *Eu, robotul* (1950) | Cele Trei Legi ale Roboticii și povești despre de ce regulile pentru mașini eșuează în moduri neașteptate. |
| Kazuo Ishiguro, *Klara și Soarele* (2021) | O însoțitoare artificială văzută din interior. Liniștită și emoționantă. |
| Douglas Hofstadter, *Gödel, Escher, Bach* (1979) | Cum pot apărea sensul și mintea din reguli simple. Solicitantă, și o carte clasică. |
| Shoshana Zuboff, *The Age of Surveillance Capitalism* (2019) | Cum au devenit datele personale materia primă a economiei tehnologice. |
| Daron Acemoglu și Simon Johnson, *Power and Progress* (2023) | Cine câștigă din noile tehnologii, din istorie până la IA. |
| Brian Christian, *The Alignment Problem* (2020) | Cât de greu este să faci IA să facă ce vrem de fapt. Foarte ușor de citit. |
| Nick Bostrom, *Superinteligența* (2014) | Argumentul original despre riscul pe termen lung. |
| Mustafa Suleyman, *The Coming Wave* (2023) | Un om din interiorul industriei (DeepMind, Microsoft) despre cum poate fi ținută sub control o tehnologie puternică. |

---

## 12. Actualizări

Această traducere nu este actualizată separat. Versiunea în engleză este cea de referință: este actualizată prima și
are istoricul complet al modificărilor. Pentru cea mai nouă versiune, vedeți <https://github.com/JorgeValente/ai-primer>.

---

## 13. Mulțumiri și autori

- **Autor și editor:** Jorge Neto Valente (WhatsApp: @jorginhovalente)
- **Scris cu:** Claude Opus 5.5 (Anthropic)
- **Traducere:** tradus din engleză cu Claude Opus 5.5 (traducere automată, încă nerevizuită de un vorbitor nativ).
  Corecturile la traducere sunt binevenite.
- **Cea mai nouă versiune:** <https://github.com/JorgeValente/ai-primer> (Markdown, PDF și traduceri). Dacă aveți o
  copie tipărită sau PDF, verificați acolo dacă există actualizări.
- **Erori:** orice erori, simplificări și estimări (mai ales prețuri și viteze) aparțin autorului. Observațiile și
  corecturile sunt foarte binevenite: semnalați orice greșeală.
- **Licență:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ro). Distribuiți și adaptați liber, cu
  menționarea autorului.
