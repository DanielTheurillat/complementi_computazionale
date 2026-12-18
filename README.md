# Complementi di Fisica Computazionale: Il modello XY 2D

L'obbiettivo di questo complemento è la simulazione numerica del modello XY in due dimensioni 
tramite l'algoritmo Metropolis-Hastings.

In particolare siamo interessati alle misure di energia, magnetizzazione, calore specifico e 
suscettività magnetica. Queste misure vengono effettuate sulle configurazioni generate
dalla MCMC (Monte Carlo Markov Chain).

Sono state ripetute molte simulazioni variando sia le dimensioni del reticolo che la temperatura
del sistema.

## Termalizzazione

Prima di poter effettuare le misure è necessario assicurarsi che la configurazione abbia raggiunto
uno stato di equilibrio, dipendente dalla temperatura scelta. Questo può richiedere un numero di
steps diverso in base alla temperatura e alle dimensioni del reticolo. Per steps si intende un
numero di aggiornamenti locali di Metropolis pari al numero di siti totali, ovvero `L^2` per un
reticolo quadrato, con `L` la larghezza. <br>
Un'altro fattore che influenza il tempo di termalizzazione è il tipo di configurazione di partenza,
infatti sono possibili due configurazioni iniziali: *hot start* e *cold start*. Per *hot start* si
intende una configurazione iniziale in cui tutti gli spin sono scelti in maniera randomica. Invece
per *cold start* si intende invece una configurazione iniziale in cui tutti gli spin sono allineati
ad una stessa direzione.<br>
Qui di seguito sono riportati vari grafici dell'energia e della magnetizzazione.

### *Cold Start*

![Andamento di energia e magnetizzazione per T=0.2](assets/images/en_magn_cold_T02.png)

![Andamento di energia e magnetizzazione per T=0.5](assets/images/en_magn_cold_T05.png)

![Andamento di energia e magnetizzazione per T=1](assets/images/en_magn_cold_T1.png)

![Andamento di energia e magnetizzazione per T=2](assets/images/en_magn_cold_T2.png)

L'andamento dell'energia si stabilizza dopo 20-30 steps, mentre la magnetizzazione
impiega un numero maggiore di step per arrivare all'equilibrio. Non sembra esserci una forte relazione tra la larghezza del reticolo ed il tempo di termalizzazione.<br>
Da questi grafici si è scelto di aspettare 1000 step per la realizzazione dell'equilibrio da una partenza *cold start*.

### *Hot Start*

![Andamento di energia e magnetizzazione per T=0.2](assets/images/en_magn_hot_T02.png) 

![Andamento di energia e magnetizzazione per T=0.5](assets/images/en_magn_hot_T05.png) 

![Andamento di energia e magnetizzazione per T=1](assets/images/en_magn_hot_T1.png)

![Andamento di energia e magnetizzazione per T=2](assets/images/en_magn_hot_T2.png) 

In questo caso la dipendenza dalla larghezza del reticolo è molto più evidente,
infatti nei reticoli più grandi si osserva come la configurazione di spin si può
assestare in uno stato meta-stabile con una energia di poco più alta dell'equilibrio.
Ciò è dovuto alla natura dell'algoritmo scelto, infatti questo ad ogni update cambia
un solo spin, ciò significa che per rompere il meta-equilibrio è necessario un grande
numero di tentativi. Si nota come anche la magnetizzazione abbia necessità di un
numero di step molto elevato per raggiungere l'equilibrio.

Per le simulazioni si è scelto di usare il *cold start* in quanto richiede un numero
minore di step di termalizzazione, come si può evincere dai graifici.

## Primi risultati

Si riportano qui i grafici ottenuti da una prima simulazione dove si sono
misurate l'energia e la magnetizzazione 10000 volte per ciascuna coppia di
temperatura e larghezza del reticolo. Ogni misura è stata realizzata mediando
i valori su uno step intero e si sono aspettati 3 step tra misure successive
per cercare di avere dei valori scorrelati.
I valori nei grafici sono poi stati ottenuti mediando le 10000 misure.

Dal grafico dell'energia si vede chiaramente come il valore dell'energia 
per sito non dipende dalla grandezza del reticolo.

![Grafico della energia per sito per larghezze del reticolo tra L=10 e L=60](assets/images/ener_L10-60_T0.1-3-50_1.png)

Riguardo la magnetizzazione invece è evidente la dipendenza dalla 
grandezza del reticolo.

![Grafico della magnetizzazione per sito per larghezze del reticolo tra L=10 e L=60](assets/images/magn_L10-60_T0.1-3-50_1.png)

Nel grafico della suscettività si nota come all'aumentare della grandezza
del reticolo il punto di massimo corrisponde a temperature più basse.
Questo è in accordo con la teoria del finite-size scaling.

![Grafico del calore specifico per larghezze del reticolo tra L=10 e L=60](assets/images/calspec_L10-60_T0.1-3-50_1.png)

Analogamente alla suscettività anche qui si vede il picco scendere di temperatura. Inoltre si vede come all'aumentare della grandezza del reticolo
il valore del massimo aumenti in modulo.

![Grafico della suscettività per larghezze del reticolo tra L=10 e L=60](assets/images/susc_L10-60_T0.1-3-50_1.png)