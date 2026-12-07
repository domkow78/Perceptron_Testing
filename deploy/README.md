# Wdrożenie na Windows Server (LAN)

Instrukcja postawienia Perceptron_Testing jako usługi Windows na dedykowanym
serwerze, dostępnej w sieci lokalnej pod `http://<IP_SERWERA>:<PORT>`
(domyślnie port **8000**).

Aplikacja jest w pełni bezstanowa (backend nic nie zapisuje do dysku/bazy),
więc **nie wymaga MariaDB/WordPressa** — jeśli serwer ma ją w specyfikacji,
to prawdopodobnie dla innej usługi współdzielącej tę maszynę.

## Architektura wdrożenia

- **Waitress** — produkcyjny serwer WSGI działający natywnie na Windows
  (serwuje tę samą Flask `app` co `python app.py` w dev, ale bez trybu debug
  i z wieloma wątkami zamiast jednowątkowego dev servera).
- **NSSM** (Non-Sucking Service Manager) — owija proces Pythona (`serve.py`)
  w prawdziwą usługę Windows: startuje przy rozruchu systemu, restartuje się
  po awarii, nie wymaga zalogowanej sesji/otwartej konsoli.

## Wymagania wstępne

1. Windows Server 2022 ze statycznym adresem IP już skonfigurowanym.
2. **Python 3.x** zainstalowany z python.org (zaznacz "Add python.exe to
   PATH" w instalatorze). Zweryfikowano na Python 3.13 z `torch==2.15.0+cpu`
   bez problemów ze wsparciem — nowsza/starsza wersja 3.x też powinna
   zadziałać, ale przy bardzo nowym Pythonie warto sprawdzić, czy PyPI ma już
   wheel dla `torch` (patrz Troubleshooting niżej).
3. **NSSM** pobrany ręcznie z <https://nssm.cc/download> (skrypt instalacyjny
   *nie* pobiera go automatycznie — serwer może nie mieć bezpośredniego
   dostępu do internetu). Rozpakuj i zanotuj ścieżkę do `nssm.exe`
   (zwykle podfolder `win64\nssm.exe` dla serwera 64-bit).
4. Repozytorium skopiowane na serwer, np. przez `git clone`:
   ```powershell
   git clone https://github.com/domkow78/Perceptron_Testing.git C:\Apps\Perceptron_Testing
   ```
   (albo dowolną inną metodą kopiowania plików, jeśli serwer nie ma gita/
   dostępu do GitHuba).

## Instalacja

Z **elevated PowerShell** (uruchom jako Administrator):

```powershell
cd C:\Apps\Perceptron_Testing\deploy
.\install_service.ps1 -NssmPath "C:\Tools\nssm\nssm.exe" -Port 8000
```

Skrypt:
1. Tworzy `backend\.venv` i instaluje `backend\requirements.txt` do niego
   (nigdy globalnie).
2. Rejestruje usługę Windows `PerceptronTesting` uruchamiającą
   `backend\serve.py` (Waitress) przez znaleziony venv.
3. Dodaje regułę zapory dla wybranego portu TCP.
4. Startuje usługę.

Jeśli instalacja pakietów Python wymaga przejścia przez firmowe proxy, dodaj
`-PipProxy "http://adres-proxy:port/"`.

## Weryfikacja

Na samym serwerze:
```powershell
Invoke-WebRequest http://localhost:8000/ -UseBasicParsing
Get-Service PerceptronTesting
```

Z innego komputera w tej samej sieci LAN, w przeglądarce:
```
http://<IP_SERWERA>:8000
```

Powinna otworzyć się strona główna z kartami Etapów 1–4 (perceptron, sieć,
PyTorch, symulacja RC).

## Aktualizacja wdrożonej wersji

```powershell
cd C:\Apps\Perceptron_Testing
git pull
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
nssm restart PerceptronTesting
```
(ścieżka do `nssm.exe` jak przy instalacji, jeśli nie jest w PATH:
`& "C:\Tools\nssm\nssm.exe" restart PerceptronTesting`)

## Deinstalacja

```powershell
cd C:\Apps\Perceptron_Testing\deploy
.\uninstall_service.ps1 -NssmPath "C:\Tools\nssm\nssm.exe" -Port 8000
```

Usuwa usługę i regułę zapory. Repozytorium, venv i logi zostają na dysku.

## Troubleshooting

**`pip install` kończy się błędem 401 / nie może rozwiązać indeksu pakietów**
— serwer może siedzieć za tym samym firmowym proxy/Artifactory co maszyna
deweloperska. Spróbuj ręcznie, bezpośrednio przez `pip`, dopasowując adres
proxy do tego konkretnego serwera:
```powershell
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt `
  --proxy http://adres-proxy:port/ `
  --index-url https://pypi.org/simple `
  --trusted-host pypi.org --trusted-host files.pythonhosted.org
```
(to dokładnie ten sam wzorzec, który działa na maszynie deweloperskiej dla
tego repo — jeśli nie zadziała na danym serwerze, zapytaj administratora
sieci o właściwy adres proxy zamiast zgadywać).

**`pip install torch` nie znajduje pasującego wheela** dla wersji
Pythona/platformy — wymuś indeks CPU-only PyTorcha:
```powershell
backend\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Usługa startuje i od razu się zatrzymuje** — sprawdź
`backend\service-stderr.log` (ścieżka ustawiona przez skrypt instalacyjny);
najczęstsza przyczyna to brakujące zależności (venv nie doinstalowany) albo
port już zajęty przez inną usługę (zmień `-Port` i zainstaluj ponownie).

**Port 80 zajęty** — jeśli na tym samym serwerze działa też IIS/Apache (np.
dla WordPressa z tej samej specyfikacji), zostaw domyślny port 8000 zamiast
80, żeby uniknąć konfliktu.
