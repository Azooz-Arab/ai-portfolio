import unittest
from rover import Brain, World, DRIVE, STOP, LEFT, RIGHT, live
from unittest.mock import patch
import socket
import threading

class TestRover(unittest.TestCase):
    def test_ranges(self):
        b = Brain()
        for cm in [0, -1, 12, 401, float('nan')]:
            self.assertEqual(b.step(cm), STOP)
        self.assertEqual(b.step(120), DRIVE)

    def test_turn_memory(self):
        b = Brain()
        self.assertEqual(b.step(25), LEFT)
        self.assertEqual(b.step(42), LEFT)
        for _ in range(15):
            action = b.step(100)
        self.assertEqual(action, DRIVE)
        self.assertEqual(b.step(31), RIGHT)

    def test_simulation(self):
        w, b = World(), Brain()
        for i in range(2000):
            w.move(b.step(w.sonar()))
        self.assertEqual(w.blocked, 0)
        self.assertGreater(w.distance, 2000)

    def test_network(self):
        for enabled in [True, False]:
            pc, board = socket.socketpair()
            with board, patch('socket.create_connection',return_value=pc):
                board.settimeout(1)
                thread=threading.Thread(target=live,args=(Brain(),'mock',enabled),daemon=True)
                thread.start()
                for seq, cm, cmd in [(1,140,'F'),(2,27,'L'),(3,0,'S')]:
                    board.sendall(f'{seq} {cm}\n'.encode())
                    self.assertEqual(board.recv(30), f"{seq} {cmd if enabled else 'S'}\n".encode())
                board.shutdown(socket.SHUT_WR)
                thread.join(1)
                self.assertFalse(thread.is_alive())

if __name__ == '__main__':
    unittest.main()
