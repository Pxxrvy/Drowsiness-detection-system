import socket
import time

HOST = "127.0.0.1"
PORT = 5000

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)

print("Waiting for LabVIEW...")

conn, addr = server.accept()

print("Connected")

while True:

    conn.send(b"0.32\n")

    time.sleep(0.1)