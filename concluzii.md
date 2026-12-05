Modelul MLP a obținut rezultate foarte bune în clasificarea stărilor Baseline și Stress, utilizând caracteristici extrase din semnalele GSR și PPG. Arhitectura rețelei neuronale este formată din două straturi ascunse, cu 64, respectiv 32 de neuroni, și utilizează funcția de activare ReLU.
În urma antrenării, modelul a ajuns la 73 de epoci și a obținut o acuratețe de 96,95%, un Balanced Accuracy de 97,62% și un F1-score de 96,75%. Matricea de confuzie indică 350 de clasificări corecte din 361 de exemple. De asemenea, modelul a identificat corect toate exemplele corespunzătoare stării Stress din setul de testare.
Graficele evidențiază scăderea progresivă a erorii de antrenare și stabilizarea acurateții pe setul de validare, indicând o convergență bună a modelului.
O observație importantă pentru susținere: datele au fost împărțite în funcție de participanți, astfel încât participanții din testare nu apar în antrenare. Totuși, deoarece datele au fost normalizate raportat la baseline-ul fiecărui participant, rezultatele nu trebuie prezentate ca o generalizare completă fără calibrare pentru persoane noi.
Verdict: implementarea MLP este funcțională, rezultatele sunt foarte bune și ai cele trei grafice necesare pentru a explica antrenarea și evaluarea modelului.

Grafice adaugate:

1)Evoluția acurateții pe setul de validare – arată cum crește acuratețea modelului de-a lungul epocilor de antrenare.

2)Evoluția erorii în timpul antrenării (Training Loss) – arată cum scade eroarea modelului pe parcursul antrenării.

3)Matricea de confuzie (Confusion Matrix) – arată câte exemple Baseline și Stress au fost clasificate corect sau greșit.