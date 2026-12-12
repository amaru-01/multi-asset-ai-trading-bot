"""Tests for retrying Alpaca position reads on temporary errors."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import requests
from alpaca.common.exceptions import APIError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from execution import broker  # noqa: E402


def api_error(status):
    response = mock.Mock(status_code=status)
    http_error = requests.HTTPError(f"{status} error", response=response)
    return APIError('{"message": "service temporary unavailable."}', http_error)


def position(symbol):
    return mock.Mock(symbol=symbol, market_value="100")


class PositionReadRetryTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(broker.time, "sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def test_503_then_success_finds_position(self):
        client = mock.Mock()
        client.get_all_positions.side_effect = [api_error(503), [position("ETHUSD")]]
        held = broker.get_open_position(client, "ETH/USD")
        self.assertEqual(held.symbol, "ETHUSD")
        self.assertEqual(client.get_all_positions.call_count, 2)
        self.sleep.assert_called_once()

    def test_connection_error_is_retried(self):
        client = mock.Mock()
        client.get_all_positions.side_effect = [requests.ConnectionError(), []]
        self.assertIsNone(broker.get_open_position(client, "BTC/USD"))
        self.assertEqual(client.get_all_positions.call_count, 2)

    def test_gives_up_after_last_attempt(self):
        client = mock.Mock()
        client.get_all_positions.side_effect = api_error(503)
        with self.assertRaises(APIError):
            broker.get_open_position(client, "BTC/USD")
        self.assertEqual(client.get_all_positions.call_count, broker.READ_RETRY_ATTEMPTS)

    def test_non_transient_error_is_not_retried(self):
        client = mock.Mock()
        client.get_all_positions.side_effect = api_error(401)
        with self.assertRaises(APIError):
            broker.get_open_position(client, "BTC/USD")
        self.assertEqual(client.get_all_positions.call_count, 1)
        self.sleep.assert_not_called()

    def test_position_value_uses_retry(self):
        client = mock.Mock()
        client.get_all_positions.side_effect = [api_error(502), [position("BTCUSD")]]
        self.assertEqual(broker.get_position_value(client, "BTC/USD"), 100.0)


class RequestTimeoutTests(unittest.TestCase):
    def test_client_session_gets_default_timeout(self):
        env = {broker.ALPACA_API_KEY_ENV: "k", broker.ALPACA_SECRET_KEY_ENV: "s"}
        with mock.patch.dict("os.environ", env):
            client = broker.create_trading_client()
        adapter = client._session.get_adapter("https://paper-api.alpaca.markets/v2/positions")
        self.assertIsInstance(adapter, broker._TimeoutAdapter)

    def test_adapter_fills_in_timeout_only_when_missing(self):
        adapter = broker._TimeoutAdapter()
        with mock.patch.object(broker.HTTPAdapter, "send") as send:
            adapter.send(mock.Mock())
            self.assertEqual(send.call_args.kwargs["timeout"], broker.REQUEST_TIMEOUT_SECONDS)
            adapter.send(mock.Mock(), timeout=3)
            self.assertEqual(send.call_args.kwargs["timeout"], 3)


if __name__ == "__main__":
    unittest.main()
