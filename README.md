# HYBONDS

bond_analyzer.py - Générateur  Rapports Obligataires HY

Projet 
 
Fonctionnalités :
  - Saisie interactive des paramètres de l'obligation (ou chargement d'un preset)
  - Pricing complet : prix dirty/clean, YTM, YTW, duration, convexité, DV01
  - Décomposition du Total Return sur horizon personnalisable
  - Scénarios directionnels (bull/base/bear/tail) avec P&L probabilisé
  - Matrice de total return - 63 combinaisons
  - Break-even analysis
  - Génération d'un rapport HTML interactif avec Chart.js
 
Usage :
  python bond_analyzer.py                     # mode interactif
  python bond_analyzer.py --preset loxam      # preset Loxam SSN 2029
  python bond_analyzer.py --preset picard     # preset Picard Surgeles 2026
  python bond_analyzer.py --no-interactive    # utilise les valeurs par défaut
