' Launch Zero service in hidden mode (no console window).
' Runs pythonw.exe in the background.

Dim root, venv, args, shell

root = "C:\Users\zer0puck\Documents\companion"
venv = root & "\.venv\Scripts\pythonw.exe"
args = "-m companion serve"

Set shell = CreateObject("WScript.Shell")

' Run hidden (window style 0), wait=false
shell.Run """" & venv & """ " & args, 0, False
