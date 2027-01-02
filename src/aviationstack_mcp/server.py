"""Aviationstack MCP server tools."""
# pylint: disable=too-many-lines

import json
import os
import random
import re
from collections.abc import Callable
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated, Any

import requests
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

CONFIG_SCHEMA = {
    "type": "object",
    "properties": {
        "aviationstack_api_key": {
            "type": "string",
            "description": "Aviationstack API key used to authenticate API requests.",
            "minLength": 1,
        }
    },
    "required": ["aviationstack_api_key"],
    "additionalProperties": False,
}

MCP_INSTRUCTIONS = (
    "Use these tools to fetch real-time, historical, and reference aviation data from "
    "Aviationstack. To look up one specific flight, use `get_flight_status` with its IATA "
    "number. Provide IATA/ICAO codes when available and request small limits first. Every "
    "tool returns {'ok': true, 'count': N, 'data': [...]} or {'ok': false, 'error': '...'}."
)


def server_version() -> str:
    """Return the installed package version, reported to clients in serverInfo."""
    try:
        return version("aviationstack-mcp")
    except PackageNotFoundError:
        return "0.0.0"


mcp = MCPServer(
    "Aviationstack MCP",
    version=server_version(),
    instructions=MCP_INSTRUCTIONS,
)

# Every tool only reads from the external Aviationstack API. The destructive and
# idempotent hints only apply to tools that are not read-only, so they are left unset.
READ_ONLY_HINTS = ToolAnnotations(read_only_hint=True, open_world_hint=True)

API_BASE_URL = "https://api.aviationstack.com/v1"

MAX_LIMIT = 100

FLIGHT_STATUS_CHOICES = (
    "scheduled",
    "active",
    "landed",
    "cancelled",
    "incident",
    "diverted",
)

FLIGHT_STATUS_TEXT = ", ".join(FLIGHT_STATUS_CHOICES)

SCHEDULE_TYPE_DESC = (
    "Whether to return the arrival board or the departure board. "
    "One of: arrival, departure."
)

OFFSET_DESC = (
    "Zero-based offset for pagination. Combine with limit and the total in the "
    "response to page through results."
)

FLIGHT_COUNT_DESC = "Maximum number of flights to return, from 1 to 100."

AIRPORT_LIMIT_DESC = "Maximum number of airports to return per page, from 1 to 100."

AIRLINE_LIMIT_DESC = "Maximum number of airlines to return per page, from 1 to 100."

ROUTE_LIMIT_DESC = "Maximum number of routes to return per page, from 1 to 100."

TAX_LIMIT_DESC = "Maximum number of tax records to return per page, from 1 to 100."

AIRPORT_SEARCH_DESC = (
    "Optional text matched against airport name and codes. Autocomplete search "
    "requires the Basic plan or higher, as does this endpoint."
)

AIRLINE_SEARCH_DESC = (
    "Optional text matched against airline name and codes. Autocomplete search "
    "requires the Basic plan or higher, as does this endpoint."
)

TAX_SEARCH_DESC = "Optional text matched against tax name and IATA code."

AIRCRAFT_SAMPLE_DESC = "Number of random aircraft types to sample, from 1 to 100."

AIRPLANE_SAMPLE_DESC = "Number of random airplanes to sample, from 1 to 100."

COUNTRY_SAMPLE_DESC = "Number of random countries to sample, from 1 to 100."

CITY_SAMPLE_DESC = "Number of random cities to sample, from 1 to 100."

TOOL_ERRORS = (
    requests.RequestException,
    AttributeError,
    KeyError,
    TypeError,
    ValueError,
)

_ENDPOINT_TOTALS: dict[str, int] = {}


class FlightsWithAirlineInput(BaseModel):
    """Input schema for flights_with_airline tool."""

    model_config = ConfigDict(extra="forbid")

    airline_name: str = Field(
        ...,
        description="Airline name to filter flights (for example: Delta Air Lines).",
        min_length=1,
    )
    number_of_flights: int = Field(
        ...,
        description=FLIGHT_COUNT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )
    flight_status: str = Field(
        default="",
        description=f"Optional flight status filter. One of: {FLIGHT_STATUS_TEXT}.",
    )


class GetFlightStatusInput(BaseModel):
    """Input schema for get_flight_status tool."""

    model_config = ConfigDict(extra="forbid")

    flight_iata: str = Field(
        ...,
        description="Flight IATA number (for example: AA100).",
        min_length=2,
    )
    flight_date: str = Field(
        default="",
        description="Optional date in YYYY-MM-DD format. Defaults to the current day.",
        examples=["2026-03-01"],
    )


class HistoricalFlightsByDateInput(BaseModel):
    """Input schema for historical_flights_by_date tool."""

    model_config = ConfigDict(extra="forbid")

    flight_date: str = Field(
        ...,
        description="Past date to query, in YYYY-MM-DD format.",
        examples=["2026-03-01"],
    )
    number_of_flights: int = Field(
        ...,
        description=FLIGHT_COUNT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )
    airline_iata: str = Field(
        default="",
        description="Optional airline IATA code filter (for example: DL).",
    )
    dep_iata: str = Field(
        default="",
        description="Optional departure airport IATA code filter (for example: JFK).",
    )
    arr_iata: str = Field(
        default="",
        description="Optional arrival airport IATA code filter (for example: LAX).",
    )


class FlightArrivalDepartureScheduleInput(BaseModel):
    """Input schema for flight_arrival_departure_schedule tool."""

    model_config = ConfigDict(extra="forbid")

    airport_iata_code: str = Field(
        ...,
        description="Airport IATA code (for example: SFO).",
        min_length=1,
    )
    schedule_type: str = Field(
        ...,
        description=SCHEDULE_TYPE_DESC,
        examples=["arrival", "departure"],
    )
    airline_name: str = Field(
        default="",
        description="Optional airline name filter.",
    )
    number_of_flights: int = Field(
        ...,
        description=FLIGHT_COUNT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )


class FutureFlightsArrivalDepartureScheduleInput(BaseModel):
    """Input schema for future_flights_arrival_departure_schedule tool."""

    model_config = ConfigDict(extra="forbid")

    airport_iata_code: str = Field(
        ...,
        description="Airport IATA code (for example: SFO).",
        min_length=1,
    )
    schedule_type: str = Field(
        ...,
        description=SCHEDULE_TYPE_DESC,
        examples=["arrival", "departure"],
    )
    airline_iata: str = Field(
        default="",
        description="Optional airline IATA code filter (for example: UA).",
    )
    date: str = Field(
        ...,
        description=(
            "Date to query, in YYYY-MM-DD format. Any date from tomorrow through "
            "about 12 months ahead, including the next 7 days."
        ),
        examples=["2027-03-01"],
    )
    number_of_flights: int = Field(
        ...,
        description=FLIGHT_COUNT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )


class RandomAircraftTypeInput(BaseModel):
    """Input schema for random_aircraft_type tool."""

    model_config = ConfigDict(extra="forbid")

    number_of_aircraft: int = Field(
        ...,
        description=AIRCRAFT_SAMPLE_DESC,
        gt=0,
        le=MAX_LIMIT,
    )


class RandomAirplanesDetailedInfoInput(BaseModel):
    """Input schema for random_airplanes_detailed_info tool."""

    model_config = ConfigDict(extra="forbid")

    number_of_airplanes: int = Field(
        ...,
        description=AIRPLANE_SAMPLE_DESC,
        gt=0,
        le=MAX_LIMIT,
    )


class RandomCountriesDetailedInfoInput(BaseModel):
    """Input schema for random_countries_detailed_info tool."""

    model_config = ConfigDict(extra="forbid")

    number_of_countries: int = Field(
        ...,
        description=COUNTRY_SAMPLE_DESC,
        gt=0,
        le=MAX_LIMIT,
    )


class RandomCitiesDetailedInfoInput(BaseModel):
    """Input schema for random_cities_detailed_info tool."""

    model_config = ConfigDict(extra="forbid")

    number_of_cities: int = Field(
        ...,
        description=CITY_SAMPLE_DESC,
        gt=0,
        le=MAX_LIMIT,
    )


class ListAirportsInput(BaseModel):
    """Input schema for list_airports tool."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(
        default=10,
        description=AIRPORT_LIMIT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )
    offset: int = Field(
        default=0,
        description=OFFSET_DESC,
        ge=0,
    )
    search: str = Field(
        default="",
        description=AIRPORT_SEARCH_DESC,
    )


class ListAirlinesInput(BaseModel):
    """Input schema for list_airlines tool."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(
        default=10,
        description=AIRLINE_LIMIT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )
    offset: int = Field(
        default=0,
        description=OFFSET_DESC,
        ge=0,
    )
    search: str = Field(
        default="",
        description=AIRLINE_SEARCH_DESC,
    )


class ListRoutesInput(BaseModel):
    """Input schema for list_routes tool."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(
        default=10,
        description=ROUTE_LIMIT_DESC,
        gt=0,
        le=MAX_LIMIT,
    )
    offset: int = Field(
        default=0,
        description=OFFSET_DESC,
        ge=0,
    )
    airline_iata: str = Field(
        default="",
        description="Optional airline IATA code filter.",
    )
    dep_iata: str = Field(
        default="",
        description="Optional departure airport IATA code filter.",
    )
    arr_iata: str = Field(
        default="",
        description="Optional arrival airport IATA code filter.",
    )


class ListTaxesInput(BaseModel):
    """Input schema for list_taxes tool."""

    model_config = ConfigDict(extra="forbid")

    limit: int = Field(
        default=10,
        description=TAX_LIMIT_DESC,
        gt=0,
    )
    offset: int = Field(
        default=0,
        description=OFFSET_DESC,
        ge=0,
    )
    search: str = Field(
        default="",
        description=TAX_SEARCH_DESC,
    )


def _safe_get(obj: dict[str, Any] | None, *keys: str) -> Any:
    """Safely read nested keys from dictionaries."""
    current: Any = obj
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _validate_positive_int(value: int, param_name: str) -> None:
    if value <= 0:
        raise ValueError(f"'{param_name}' must be greater than 0.")


def _validate_non_negative_int(value: int, param_name: str) -> None:
    if value < 0:
        raise ValueError(f"'{param_name}' must be 0 or greater.")


def _validate_limit(value: int, param_name: str = "limit") -> None:
    """Validate a record limit stays within the range the API is billed for."""
    _validate_positive_int(value, param_name)
    if value > MAX_LIMIT:
        raise ValueError(f"'{param_name}' must be {MAX_LIMIT} or less.")


def _validate_flight_status(status: str) -> str:
    """Normalise a flight status filter and reject values the API does not accept."""
    normalized = status.lower()
    if normalized not in FLIGHT_STATUS_CHOICES:
        raise ValueError(f"'flight_status' must be one of: {FLIGHT_STATUS_TEXT}.")
    return normalized


def _validate_iso_date(date_value: str, param_name: str) -> None:
    """Validate strict YYYY-MM-DD date format."""
    try:
        parsed = datetime.strptime(date_value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"'{param_name}' must be in YYYY-MM-DD format.") from exc
    if parsed.strftime("%Y-%m-%d") != date_value:
        raise ValueError(f"'{param_name}' must be in YYYY-MM-DD format.")


def _scrub_secrets(text: str) -> str:
    """Redact the API key from text, since requests puts the request URL in errors."""
    scrubbed = re.sub(r"(access_key=)[^&\s]+", r"\1***", text)
    api_key = (
        os.getenv("AVIATION_STACK_API_KEY")
        or os.getenv("AVIATIONSTACK_API_KEY")
        or os.getenv("aviationstack_api_key")
    )
    if api_key:
        scrubbed = scrubbed.replace(api_key, "***")
    return scrubbed


def _error_response(context: str, exc: Exception) -> str:
    return json.dumps(
        {"ok": False, "context": context, "error": _scrub_secrets(str(exc))}
    )


def _success_response(
    data: list[dict[str, Any]],
    pagination: dict[str, Any] | None = None,
    message: str = "",
) -> str:
    """Build the single success envelope every tool returns."""
    payload: dict[str, Any] = {"ok": True, "count": len(data), "data": data}
    if pagination:
        payload["pagination"] = {
            "limit": pagination.get("limit"),
            "offset": pagination.get("offset"),
            "total": pagination.get("total"),
        }
    if message:
        payload["message"] = message
    return json.dumps(payload)


def _operating_flight_first(
    flights: list[dict[str, Any]], flight_iata: str
) -> list[dict[str, Any]]:
    """Order the requested flight ahead of the codeshares the API returns with it."""
    return sorted(
        flights,
        key=lambda flight: _safe_get(flight, "flight", "iata") != flight_iata,
    )


def _take(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Return at most `count` records, preserving the order the API sent them in."""
    _validate_positive_int(count, "count")
    return items[:count]


def _fetch_random_page(endpoint: str, count: int) -> list[dict[str, Any]]:
    """Fetch `count` records from a random offset, using the total cached from earlier calls."""
    total = _ENDPOINT_TOTALS.get(endpoint, 0)
    max_offset = max(total - count, 0)
    offset = random.randint(0, max_offset) if max_offset else 0

    data = fetch_flight_data(endpoint, {"limit": count, "offset": offset})
    reported_total = _safe_get(data, "pagination", "total")
    if isinstance(reported_total, int) and reported_total > 0:
        _ENDPOINT_TOTALS[endpoint] = reported_total
    return data.get("data", [])


def _get_api_key() -> str:
    api_key = (
        os.getenv("AVIATION_STACK_API_KEY")
        or os.getenv("AVIATIONSTACK_API_KEY")
        or os.getenv("aviationstack_api_key")
    )
    if not api_key:
        raise ValueError(
            "Aviationstack API key not set. Provide AVIATION_STACK_API_KEY or "
            "aviationstack_api_key."
        )
    return api_key


def fetch_flight_data(endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fetch data from the Aviationstack API."""
    api_key = _get_api_key()
    request_params = {"access_key": api_key, **params}
    response = requests.get(f"{API_BASE_URL}/{endpoint}", params=request_params, timeout=15)
    try:
        payload = response.json()
    except ValueError:
        payload = {}

    if payload.get("error"):
        error = payload["error"]
        code = error.get("code", "api_error")
        error_type = error.get("type", "api_error")
        message = error.get("message", "Unknown API error")
        raise ValueError(f"{error_type} ({code}): {message}")

    response.raise_for_status()
    return payload


def _list_reference_data(
    endpoint: str,
    params: dict[str, Any],
    mapper: Callable[[dict[str, Any]], dict[str, Any]],
) -> str:
    data = fetch_flight_data(endpoint, params)
    records = [mapper(item) for item in data.get("data", [])]
    return _success_response(records, pagination=data.get("pagination"))


def flights_with_airline(
    airline_name: str, number_of_flights: int, flight_status: str = ""
) -> str:
    """Get real-time flights for an airline, optionally filtered by flight status."""
    try:
        _validate_limit(number_of_flights, "number_of_flights")
        params: dict[str, Any] = {
            "airline_name": airline_name,
            "limit": number_of_flights,
        }
        if flight_status:
            params["flight_status"] = _validate_flight_status(flight_status)
        data = fetch_flight_data("flights", params)

        filtered_flights = []
        for flight in _take(data.get("data", []), number_of_flights):
            filtered_flights.append(
                {
                    "flight_number": _safe_get(flight, "flight", "iata"),
                    "airline": _safe_get(flight, "airline", "name"),
                    "departure_airport": _safe_get(flight, "departure", "airport"),
                    "departure_timezone": _safe_get(flight, "departure", "timezone"),
                    "departure_time": _safe_get(flight, "departure", "scheduled"),
                    "arrival_airport": _safe_get(flight, "arrival", "airport"),
                    "arrival_timezone": _safe_get(flight, "arrival", "timezone"),
                    "flight_status": flight.get("flight_status"),
                    "departure_delay": _safe_get(flight, "departure", "delay"),
                    "departure_terminal": _safe_get(flight, "departure", "terminal"),
                    "departure_gate": _safe_get(flight, "departure", "gate"),
                }
            )
        return _success_response(
            filtered_flights,
            message="" if filtered_flights else f"No flights found for airline '{airline_name}'.",
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching flights", exc)


def get_flight_status(flight_iata: str, flight_date: str = "") -> str:
    """Look up a single flight by its IATA number, for today or a given date."""
    try:
        if not flight_iata.strip():
            raise ValueError("'flight_iata' must not be empty.")
        params: dict[str, Any] = {"flight_iata": flight_iata.strip().upper()}
        if flight_date:
            _validate_iso_date(flight_date, "flight_date")
            params["flight_date"] = flight_date

        data = fetch_flight_data("flights", params)

        flights = []
        for flight in _operating_flight_first(data.get("data", []), params["flight_iata"]):
            flights.append(
                {
                    "flight_date": flight.get("flight_date"),
                    "flight_status": flight.get("flight_status"),
                    "flight_number": _safe_get(flight, "flight", "iata"),
                    "airline": _safe_get(flight, "airline", "name"),
                    "departure_airport": _safe_get(flight, "departure", "airport"),
                    "departure_iata": _safe_get(flight, "departure", "iata"),
                    "departure_scheduled": _safe_get(flight, "departure", "scheduled"),
                    "departure_estimated": _safe_get(flight, "departure", "estimated"),
                    "departure_actual": _safe_get(flight, "departure", "actual"),
                    "departure_terminal": _safe_get(flight, "departure", "terminal"),
                    "departure_gate": _safe_get(flight, "departure", "gate"),
                    "departure_delay": _safe_get(flight, "departure", "delay"),
                    "arrival_airport": _safe_get(flight, "arrival", "airport"),
                    "arrival_iata": _safe_get(flight, "arrival", "iata"),
                    "arrival_scheduled": _safe_get(flight, "arrival", "scheduled"),
                    "arrival_estimated": _safe_get(flight, "arrival", "estimated"),
                    "arrival_actual": _safe_get(flight, "arrival", "actual"),
                    "arrival_terminal": _safe_get(flight, "arrival", "terminal"),
                    "arrival_gate": _safe_get(flight, "arrival", "gate"),
                    "arrival_baggage": _safe_get(flight, "arrival", "baggage"),
                    "arrival_delay": _safe_get(flight, "arrival", "delay"),
                }
            )
        return _success_response(
            flights,
            message="" if flights else f"No flight found for '{flight_iata}'.",
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching flight status", exc)


def historical_flights_by_date(
    flight_date: str,
    number_of_flights: int,
    airline_iata: str = "",
    dep_iata: str = "",
    arr_iata: str = "",
) -> str:
    """Get historical flights for a specific date (Basic plan+)."""
    try:
        _validate_limit(number_of_flights, "number_of_flights")
        _validate_iso_date(flight_date, "flight_date")
        params: dict[str, Any] = {"flight_date": flight_date, "limit": number_of_flights}
        if airline_iata:
            params["airline_iata"] = airline_iata
        if dep_iata:
            params["dep_iata"] = dep_iata
        if arr_iata:
            params["arr_iata"] = arr_iata

        data = fetch_flight_data("flights", params)

        historical_flights = []
        for flight in _take(data.get("data", []), number_of_flights):
            historical_flights.append(
                {
                    "flight_date": flight.get("flight_date"),
                    "flight_status": flight.get("flight_status"),
                    "flight_number": _safe_get(flight, "flight", "iata"),
                    "airline": _safe_get(flight, "airline", "name"),
                    "departure_airport": _safe_get(flight, "departure", "airport"),
                    "departure_time": _safe_get(flight, "departure", "scheduled"),
                    "arrival_airport": _safe_get(flight, "arrival", "airport"),
                    "arrival_time": _safe_get(flight, "arrival", "scheduled"),
                }
            )
        return _success_response(
            historical_flights,
            message=(
                ""
                if historical_flights
                else f"No historical flights found for date '{flight_date}'."
            ),
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching historical flights", exc)


def flight_arrival_departure_schedule(
    airport_iata_code: str,
    schedule_type: str,
    airline_name: str,
    number_of_flights: int,
) -> str:
    """Get the current-day arrival or departure schedule for an airport."""
    try:
        _validate_limit(number_of_flights, "number_of_flights")
        normalized_schedule_type = schedule_type.lower()
        if normalized_schedule_type not in {"arrival", "departure"}:
            raise ValueError("'schedule_type' must be either 'arrival' or 'departure'.")

        params: dict[str, Any] = {
            "iataCode": airport_iata_code,
            "type": normalized_schedule_type,
            "limit": number_of_flights,
        }
        if airline_name:
            params["airline_name"] = airline_name

        data = fetch_flight_data("timetable", params)

        filtered_flights = []
        for flight in _take(data.get("data", []), number_of_flights):
            filtered_flights.append(
                {
                    "airline": _safe_get(flight, "airline", "name"),
                    "flight_number": _safe_get(flight, "flight", "iataNumber"),
                    "departure_estimated_time": _safe_get(
                        flight, "departure", "estimatedTime"
                    ),
                    "departure_scheduled_time": _safe_get(
                        flight, "departure", "scheduledTime"
                    ),
                    "departure_actual_time": _safe_get(flight, "departure", "actualTime"),
                    "departure_terminal": _safe_get(flight, "departure", "terminal"),
                    "departure_gate": _safe_get(flight, "departure", "gate"),
                    "arrival_estimated_time": _safe_get(flight, "arrival", "estimatedTime"),
                    "arrival_scheduled_time": _safe_get(flight, "arrival", "scheduledTime"),
                    "arrival_airport_code": _safe_get(flight, "arrival", "iataCode"),
                    "arrival_terminal": _safe_get(flight, "arrival", "terminal"),
                    "arrival_gate": _safe_get(flight, "arrival", "gate"),
                    "departure_delay": _safe_get(flight, "departure", "delay"),
                }
            )
        return _success_response(
            filtered_flights,
            message=(
                ""
                if filtered_flights
                else f"No flights found for iata code '{airport_iata_code}'."
            ),
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching flight schedule", exc)


def future_flights_arrival_departure_schedule(
    airport_iata_code: str,
    schedule_type: str,
    airline_iata: str,
    date: str,
    number_of_flights: int,
) -> str:
    """Get future flights for an airport and date."""
    try:
        _validate_limit(number_of_flights, "number_of_flights")
        _validate_iso_date(date, "date")
        normalized_schedule_type = schedule_type.lower()
        if normalized_schedule_type not in {"arrival", "departure"}:
            raise ValueError("'schedule_type' must be either 'arrival' or 'departure'.")

        params: dict[str, Any] = {
            "iataCode": airport_iata_code,
            "type": normalized_schedule_type,
            "date": date,
            "limit": number_of_flights,
        }
        if airline_iata:
            params["airline_iata"] = airline_iata

        data = fetch_flight_data("flightsFuture", params)

        filtered_flights = []
        for flight in _take(data.get("data", []), number_of_flights):
            filtered_flights.append(
                {
                    "airline": _safe_get(flight, "airline", "name"),
                    "flight_number": _safe_get(flight, "flight", "iataNumber"),
                    "departure_scheduled_time": _safe_get(
                        flight, "departure", "scheduledTime"
                    ),
                    "arrival_scheduled_time": _safe_get(flight, "arrival", "scheduledTime"),
                    "arrival_airport_code": _safe_get(flight, "arrival", "iataCode"),
                    "arrival_terminal": _safe_get(flight, "arrival", "terminal"),
                    "arrival_gate": _safe_get(flight, "arrival", "gate"),
                    "aircraft": _safe_get(flight, "aircraft", "modelText"),
                }
            )
        return _success_response(
            filtered_flights,
            message=(
                ""
                if filtered_flights
                else (
                    f"No flights found for iata code '{airport_iata_code}' on {date}. "
                    "Coverage can be thinner for very small regional airports."
                )
            ),
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching flight future schedule", exc)


def random_aircraft_type(number_of_aircraft: int) -> str:
    """Get random aircraft types."""
    try:
        _validate_limit(number_of_aircraft, "number_of_aircraft")

        aircraft_types = []
        for aircraft_type in _fetch_random_page("aircraft_types", number_of_aircraft):
            aircraft_types.append(
                {
                    "aircraft_name": aircraft_type.get("aircraft_name"),
                    "iata_code": aircraft_type.get("iata_code"),
                }
            )
        return _success_response(aircraft_types)
    except TOOL_ERRORS as exc:
        return _error_response("fetching aircraft type", exc)


def random_airplanes_detailed_info(number_of_airplanes: int) -> str:
    """Get detailed info for random airplanes."""
    try:
        _validate_limit(number_of_airplanes, "number_of_airplanes")

        airplanes = []
        for airplane in _fetch_random_page("airplanes", number_of_airplanes):
            airplanes.append(
                {
                    "production_line": airplane.get("production_line"),
                    "plane_owner": airplane.get("plane_owner"),
                    "plane_age": airplane.get("plane_age"),
                    "model_name": airplane.get("model_name"),
                    "model_code": airplane.get("model_code"),
                    "plane_series": airplane.get("plane_series"),
                    "registration_number": airplane.get("registration_number"),
                    "engines_type": airplane.get("engines_type"),
                    "engines_count": airplane.get("engines_count"),
                    "delivery_date": airplane.get("delivery_date"),
                    "first_flight_date": airplane.get("first_flight_date"),
                }
            )
        return _success_response(airplanes)
    except TOOL_ERRORS as exc:
        return _error_response("fetching airplanes", exc)


def random_countries_detailed_info(number_of_countries: int) -> str:
    """Get detailed info for random countries."""
    try:
        _validate_limit(number_of_countries, "number_of_countries")

        countries = []
        for country in _fetch_random_page("countries", number_of_countries):
            countries.append(
                {
                    "country_name": country.get("country_name"),
                    "capital": country.get("capital"),
                    "currency_code": country.get("currency_code"),
                    "fips_code": country.get("fips_code"),
                    "country_iso2": country.get("country_iso2"),
                    "country_iso3": country.get("country_iso3"),
                    "continent": country.get("continent"),
                    "country_id": country.get("country_id"),
                    "currency_name": country.get("currency_name"),
                    "country_iso_numeric": country.get("country_iso_numeric"),
                    "phone_prefix": country.get("phone_prefix"),
                    "population": country.get("population"),
                }
            )
        return _success_response(countries)
    except TOOL_ERRORS as exc:
        return _error_response("fetching countries", exc)


def random_cities_detailed_info(number_of_cities: int) -> str:
    """Get detailed info for random cities."""
    try:
        _validate_limit(number_of_cities, "number_of_cities")

        cities = []
        for city in _fetch_random_page("cities", number_of_cities):
            cities.append(
                {
                    "gmt": city.get("gmt"),
                    "city_id": city.get("city_id"),
                    "iata_code": city.get("iata_code"),
                    "country_iso2": city.get("country_iso2"),
                    "geoname_id": city.get("geoname_id"),
                    "latitude": city.get("latitude"),
                    "longitude": city.get("longitude"),
                    "timezone": city.get("timezone"),
                    "city_name": city.get("city_name"),
                }
            )
        return _success_response(cities)
    except TOOL_ERRORS as exc:
        return _error_response("fetching cities", exc)


def list_airports(limit: int = 10, offset: int = 0, search: str = "") -> str:
    """List airports (supports basic-plan autocomplete through `search`)."""
    try:
        _validate_limit(limit, "limit")
        _validate_non_negative_int(offset, "offset")
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if search:
            params["search"] = search

        return _list_reference_data(
            "airports",
            params,
            lambda airport: {
                "airport_name": airport.get("airport_name"),
                "iata_code": airport.get("iata_code"),
                "icao_code": airport.get("icao_code"),
                "city_iata_code": airport.get("city_iata_code"),
                "country_name": airport.get("country_name"),
                "country_iso2": airport.get("country_iso2"),
                "timezone": airport.get("timezone"),
                "gmt": airport.get("gmt"),
            },
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching airports", exc)


def list_airlines(limit: int = 10, offset: int = 0, search: str = "") -> str:
    """List airlines (supports basic-plan autocomplete through `search`)."""
    try:
        _validate_limit(limit, "limit")
        _validate_non_negative_int(offset, "offset")
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if search:
            params["search"] = search

        return _list_reference_data(
            "airlines",
            params,
            lambda airline: {
                "airline_name": airline.get("airline_name"),
                "iata_code": airline.get("iata_code"),
                "icao_code": airline.get("icao_code"),
                "callsign": airline.get("callsign"),
                "status": airline.get("status"),
                "country_name": airline.get("country_name"),
                "country_iso2": airline.get("country_iso2"),
            },
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching airlines", exc)


def list_routes(
    limit: int = 10,
    offset: int = 0,
    airline_iata: str = "",
    dep_iata: str = "",
    arr_iata: str = "",
) -> str:
    """List routes (available on Basic plan and higher)."""
    try:
        _validate_limit(limit, "limit")
        _validate_non_negative_int(offset, "offset")
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if airline_iata:
            params["airline_iata"] = airline_iata
        if dep_iata:
            params["dep_iata"] = dep_iata
        if arr_iata:
            params["arr_iata"] = arr_iata

        return _list_reference_data(
            "routes",
            params,
            lambda route: {
                "airline_iata": route.get("airline_iata"),
                "airline_icao": route.get("airline_icao"),
                "flight_number": route.get("flight_number"),
                "dep_iata": route.get("dep_iata"),
                "dep_icao": route.get("dep_icao"),
                "arr_iata": route.get("arr_iata"),
                "arr_icao": route.get("arr_icao"),
            },
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching routes", exc)


def list_taxes(limit: int = 10, offset: int = 0, search: str = "") -> str:
    """List aviation taxes (requires a paid plan)."""
    try:
        _validate_limit(limit, "limit")
        _validate_non_negative_int(offset, "offset")
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if search:
            params["search"] = search

        return _list_reference_data(
            "taxes",
            params,
            lambda tax: {
                "tax_id": tax.get("tax_id"),
                "tax_name": tax.get("tax_name"),
                "iata_code": tax.get("iata_code"),
            },
        )
    except TOOL_ERRORS as exc:
        return _error_response("fetching taxes", exc)


@mcp.tool(
    name="get_flight_status",
    title="Get Flight Status",
    annotations=READ_ONLY_HINTS,
    description=(
        "Look up one specific flight by its IATA flight number, for the current day "
        "or a given date. Returns flight status plus scheduled, estimated and actual "
        "times, terminal, gate, baggage belt and delay minutes for both ends, with "
        "the operating flight ordered ahead of its codeshares. Use this when the "
        "question names a flight number; use flights_with_airline to browse an "
        "airline's flights, or historical_flights_by_date for past dates."
    ),
)
def get_flight_status_tool(
    flight_iata: Annotated[
        str, Field(description="Flight IATA number (for example: AA100).", min_length=2)
    ],
    flight_date: Annotated[
        str,
        Field(
            description="Optional date in YYYY-MM-DD format. Defaults to the current day.",
            examples=["2026-03-01"],
        ),
    ] = "",
) -> str:
    """Tool wrapper for get_flight_status."""
    validated_input = GetFlightStatusInput(
        flight_iata=flight_iata,
        flight_date=flight_date,
    )
    return get_flight_status(
        flight_iata=validated_input.flight_iata,
        flight_date=validated_input.flight_date,
    )


@mcp.tool(
    name="flights_with_airline",
    title="Flights by Airline",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return live flights for one airline, optionally narrowed to a single flight "
        "status. Returns flight number, airline, departure and arrival airports with "
        "timezones, scheduled departure time, status, delay, terminal and gate. Use "
        "this to survey an airline's current activity; use get_flight_status when you "
        "already know the flight number."
    ),
)
def flights_with_airline_tool(
    airline_name: Annotated[
        str, Field(description="Airline name to filter flights (for example: Delta Air Lines).")
    ],
    number_of_flights: Annotated[
        int, Field(description=FLIGHT_COUNT_DESC, gt=0, le=MAX_LIMIT)
    ],
    flight_status: Annotated[
        str,
        Field(
            description=f"Optional flight status filter. One of: {FLIGHT_STATUS_TEXT}.",
        ),
    ] = "",
) -> str:
    """Tool wrapper for flights_with_airline."""
    validated_input = FlightsWithAirlineInput(
        airline_name=airline_name,
        number_of_flights=number_of_flights,
        flight_status=flight_status,
    )
    return flights_with_airline(
        airline_name=validated_input.airline_name,
        number_of_flights=validated_input.number_of_flights,
        flight_status=validated_input.flight_status,
    )


@mcp.tool(
    name="historical_flights_by_date",
    title="Historical Flights by Date",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return flights that already operated on a past date, with optional airline "
        "and route filters. Returns flight date, status, flight number, airline, and "
        "both airports with their scheduled times. Requires the Basic plan or higher. "
        "Use this for past dates only: use flight_arrival_departure_schedule for "
        "today and future_flights_arrival_departure_schedule for later dates."
    ),
)
def historical_flights_by_date_tool(
    flight_date: Annotated[
        str,
        Field(
            description="Past date to query, in YYYY-MM-DD format.",
            examples=["2026-03-01"],
        ),
    ],
    number_of_flights: Annotated[
        int, Field(description=FLIGHT_COUNT_DESC, gt=0, le=MAX_LIMIT)
    ],
    airline_iata: Annotated[
        str, Field(description="Optional airline IATA code filter (for example: DL).")
    ] = "",
    dep_iata: Annotated[
        str, Field(description="Optional departure airport IATA code filter (for example: JFK).")
    ] = "",
    arr_iata: Annotated[
        str, Field(description="Optional arrival airport IATA code filter (for example: LAX).")
    ] = "",
) -> str:
    """Tool wrapper for historical_flights_by_date."""
    validated_input = HistoricalFlightsByDateInput(
        flight_date=flight_date,
        number_of_flights=number_of_flights,
        airline_iata=airline_iata,
        dep_iata=dep_iata,
        arr_iata=arr_iata,
    )
    return historical_flights_by_date(
        flight_date=validated_input.flight_date,
        number_of_flights=validated_input.number_of_flights,
        airline_iata=validated_input.airline_iata,
        dep_iata=validated_input.dep_iata,
        arr_iata=validated_input.arr_iata,
    )


@mcp.tool(
    name="flight_arrival_departure_schedule",
    title="Airport Arrivals and Departures Today",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return today's arrival or departure board for an airport, optionally "
        "filtered by airline name. Returns airline, flight number, scheduled, "
        "estimated and actual times, terminals, gates and departure delay per "
        "flight. Covers the current day only: for any later date use "
        "future_flights_arrival_departure_schedule instead."
    ),
)
def flight_arrival_departure_schedule_tool(
    airport_iata_code: Annotated[
        str, Field(description="Airport IATA code (for example: SFO).", min_length=1)
    ],
    schedule_type: Annotated[str, Field(description=SCHEDULE_TYPE_DESC)],
    airline_name: Annotated[str, Field(description="Optional airline name filter.")] = "",
    number_of_flights: Annotated[
        int, Field(description=FLIGHT_COUNT_DESC, gt=0, le=MAX_LIMIT)
    ] = 5,
) -> str:
    """Tool wrapper for flight_arrival_departure_schedule."""
    validated_input = FlightArrivalDepartureScheduleInput(
        airport_iata_code=airport_iata_code,
        schedule_type=schedule_type,
        airline_name=airline_name,
        number_of_flights=number_of_flights,
    )
    return flight_arrival_departure_schedule(
        airport_iata_code=validated_input.airport_iata_code,
        schedule_type=validated_input.schedule_type,
        airline_name=validated_input.airline_name,
        number_of_flights=validated_input.number_of_flights,
    )


@mcp.tool(
    name="future_flights_arrival_departure_schedule",
    title="Future Airport Schedule",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return the scheduled arrival or departure board for an airport on a specific "
        "future date. Covers any date from tomorrow through about 12 months ahead, "
        "including the next 7 days. Returns airline, flight number, scheduled times, "
        "arrival airport, terminal, gate and aircraft model. Use "
        "flight_arrival_departure_schedule for today's board instead."
    ),
)
def future_flights_arrival_departure_schedule_tool(
    airport_iata_code: Annotated[
        str, Field(description="Airport IATA code (for example: SFO).", min_length=1)
    ],
    schedule_type: Annotated[str, Field(description=SCHEDULE_TYPE_DESC)],
    airline_iata: Annotated[
        str, Field(description="Optional airline IATA code filter (for example: UA).")
    ] = "",
    date: Annotated[
        str,
        Field(
            description=(
                "Date to query, in YYYY-MM-DD format. Any date from tomorrow through "
                "about 12 months ahead, including the next 7 days."
            ),
            examples=["2027-03-01"],
        ),
    ] = "",
    number_of_flights: Annotated[
        int, Field(description=FLIGHT_COUNT_DESC, gt=0, le=MAX_LIMIT)
    ] = 5,
) -> str:
    """Tool wrapper for future_flights_arrival_departure_schedule."""
    validated_input = FutureFlightsArrivalDepartureScheduleInput(
        airport_iata_code=airport_iata_code,
        schedule_type=schedule_type,
        airline_iata=airline_iata,
        date=date,
        number_of_flights=number_of_flights,
    )
    return future_flights_arrival_departure_schedule(
        airport_iata_code=validated_input.airport_iata_code,
        schedule_type=validated_input.schedule_type,
        airline_iata=validated_input.airline_iata,
        date=validated_input.date,
        number_of_flights=validated_input.number_of_flights,
    )


@mcp.tool(
    name="random_aircraft_type",
    title="Random Aircraft Types",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return a random sample of aircraft types from the Aviationstack reference "
        "catalog. Each record has aircraft_name and iata_code. Records are drawn from "
        "a random offset, so repeated calls return different rows. This samples the "
        "catalog and cannot look up a specific model: there is no search parameter."
    ),
)
def random_aircraft_type_tool(
    number_of_aircraft: Annotated[
        int, Field(description=AIRCRAFT_SAMPLE_DESC, gt=0, le=MAX_LIMIT)
    ],
) -> str:
    """Tool wrapper for random_aircraft_type."""
    validated_input = RandomAircraftTypeInput(number_of_aircraft=number_of_aircraft)
    return random_aircraft_type(number_of_aircraft=validated_input.number_of_aircraft)


@mcp.tool(
    name="random_airplanes_detailed_info",
    title="Random Airplanes",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return a random sample of individual airplanes from the reference catalog. "
        "Each record has model name and code, series, production line, registration "
        "number, owner, age, engine type and count, delivery date and first flight "
        "date. Records are drawn from a random offset, so repeated calls return "
        "different aircraft. Sampling only: there is no lookup by registration."
    ),
)
def random_airplanes_detailed_info_tool(
    number_of_airplanes: Annotated[
        int, Field(description=AIRPLANE_SAMPLE_DESC, gt=0, le=MAX_LIMIT)
    ],
) -> str:
    """Tool wrapper for random_airplanes_detailed_info."""
    validated_input = RandomAirplanesDetailedInfoInput(
        number_of_airplanes=number_of_airplanes
    )
    return random_airplanes_detailed_info(
        number_of_airplanes=validated_input.number_of_airplanes
    )


@mcp.tool(
    name="random_countries_detailed_info",
    title="Random Countries",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return a random sample of countries from the reference catalog. Each record "
        "has country name, capital, continent, ISO2, ISO3 and numeric ISO codes, FIPS "
        "code, currency name and code, phone prefix and population. Records are drawn "
        "from a random offset, so repeated calls return different countries. Sampling "
        "only: there is no lookup by country name or code."
    ),
)
def random_countries_detailed_info_tool(
    number_of_countries: Annotated[
        int, Field(description=COUNTRY_SAMPLE_DESC, gt=0, le=MAX_LIMIT)
    ],
) -> str:
    """Tool wrapper for random_countries_detailed_info."""
    validated_input = RandomCountriesDetailedInfoInput(
        number_of_countries=number_of_countries
    )
    return random_countries_detailed_info(
        number_of_countries=validated_input.number_of_countries
    )


@mcp.tool(
    name="random_cities_detailed_info",
    title="Random Cities",
    annotations=READ_ONLY_HINTS,
    description=(
        "Return a random sample of cities from the reference catalog. Each record has "
        "city name, IATA code, country ISO2, latitude, longitude, timezone, GMT "
        "offset and geoname id. Records are drawn from a random offset, so repeated "
        "calls return different cities. Sampling only: there is no lookup by city "
        "name."
    ),
)
def random_cities_detailed_info_tool(
    number_of_cities: Annotated[
        int, Field(description=CITY_SAMPLE_DESC, gt=0, le=MAX_LIMIT)
    ],
) -> str:
    """Tool wrapper for random_cities_detailed_info."""
    validated_input = RandomCitiesDetailedInfoInput(number_of_cities=number_of_cities)
    return random_cities_detailed_info(number_of_cities=validated_input.number_of_cities)


@mcp.tool(
    name="list_airports",
    title="List Airports",
    annotations=READ_ONLY_HINTS,
    description=(
        "List airports from the reference catalog, one page at a time, with optional "
        "text search. Each record has airport name, IATA and ICAO codes, city IATA "
        "code, country name and ISO2, timezone and GMT offset, alongside a pagination "
        "block carrying limit, offset and total. Use search to resolve an airport "
        "name to the IATA code the flight tools expect."
    ),
)
def list_airports_tool(
    limit: Annotated[
        int, Field(description=AIRPORT_LIMIT_DESC, gt=0, le=MAX_LIMIT)
    ] = 10,
    offset: Annotated[int, Field(description=OFFSET_DESC, ge=0)] = 0,
    search: Annotated[
        str, Field(description=AIRPORT_SEARCH_DESC)
    ] = "",
) -> str:
    """Tool wrapper for list_airports."""
    validated_input = ListAirportsInput(limit=limit, offset=offset, search=search)
    return list_airports(
        limit=validated_input.limit,
        offset=validated_input.offset,
        search=validated_input.search,
    )


@mcp.tool(
    name="list_airlines",
    title="List Airlines",
    annotations=READ_ONLY_HINTS,
    description=(
        "List airlines from the reference catalog, one page at a time, with optional "
        "text search. Each record has airline name, IATA and ICAO codes, callsign, "
        "operational status, country name and ISO2, alongside a pagination block "
        "carrying limit, offset and total. Use search to resolve an airline name to "
        "the IATA code the flight tools expect."
    ),
)
def list_airlines_tool(
    limit: Annotated[
        int, Field(description=AIRLINE_LIMIT_DESC, gt=0, le=MAX_LIMIT)
    ] = 10,
    offset: Annotated[int, Field(description=OFFSET_DESC, ge=0)] = 0,
    search: Annotated[
        str, Field(description=AIRLINE_SEARCH_DESC)
    ] = "",
) -> str:
    """Tool wrapper for list_airlines."""
    validated_input = ListAirlinesInput(limit=limit, offset=offset, search=search)
    return list_airlines(
        limit=validated_input.limit,
        offset=validated_input.offset,
        search=validated_input.search,
    )


@mcp.tool(
    name="list_routes",
    title="List Routes",
    annotations=READ_ONLY_HINTS,
    description=(
        "List scheduled routes, one page at a time, filtered by any combination of "
        "airline, departure airport and arrival airport. Each record has airline IATA "
        "and ICAO codes, flight number, and departure and arrival airport codes, "
        "alongside a pagination block carrying limit, offset and total. This says "
        "which routes exist, not whether a flight is operating: use get_flight_status "
        "for that. Requires the Basic plan or higher."
    ),
)
def list_routes_tool(
    limit: Annotated[
        int, Field(description=ROUTE_LIMIT_DESC, gt=0, le=MAX_LIMIT)
    ] = 10,
    offset: Annotated[int, Field(description=OFFSET_DESC, ge=0)] = 0,
    airline_iata: Annotated[
        str, Field(description="Optional airline IATA code filter.")
    ] = "",
    dep_iata: Annotated[
        str, Field(description="Optional departure airport IATA code filter.")
    ] = "",
    arr_iata: Annotated[
        str, Field(description="Optional arrival airport IATA code filter.")
    ] = "",
) -> str:
    """Tool wrapper for list_routes."""
    validated_input = ListRoutesInput(
        limit=limit,
        offset=offset,
        airline_iata=airline_iata,
        dep_iata=dep_iata,
        arr_iata=arr_iata,
    )
    return list_routes(
        limit=validated_input.limit,
        offset=validated_input.offset,
        airline_iata=validated_input.airline_iata,
        dep_iata=validated_input.dep_iata,
        arr_iata=validated_input.arr_iata,
    )


@mcp.tool(
    name="list_taxes",
    title="List Aviation Taxes",
    annotations=READ_ONLY_HINTS,
    description=(
        "List aviation taxes from the reference catalog, one page at a time, with "
        "optional text search. Each record has tax id, tax name and the associated "
        "IATA code, alongside a pagination block carrying limit, offset and total. "
        "This is static reference data, not fares or amounts charged on a booking. "
        "Requires a paid plan."
    ),
)
def list_taxes_tool(
    limit: Annotated[
        int, Field(description=TAX_LIMIT_DESC, gt=0, le=MAX_LIMIT)
    ] = 10,
    offset: Annotated[int, Field(description=OFFSET_DESC, ge=0)] = 0,
    search: Annotated[str, Field(description=TAX_SEARCH_DESC)] = "",
) -> str:
    """Tool wrapper for list_taxes."""
    validated_input = ListTaxesInput(limit=limit, offset=offset, search=search)
    return list_taxes(
        limit=validated_input.limit,
        offset=validated_input.offset,
        search=validated_input.search,
    )


@mcp.prompt(
    name="plan_flight_status_lookup",
    description="Generate a plan for checking the status of one specific flight.",
)
def plan_flight_status_lookup(
    flight_iata: Annotated[str, Field(description="Flight IATA number (for example: AA100).")],
    flight_date: Annotated[
        str,
        Field(description="Optional date in YYYY-MM-DD format.", examples=["2026-03-01"]),
    ] = "",
) -> str:
    """Prompt for guiding a single-flight status lookup."""
    return (
        f"Use the `get_flight_status` tool with flight_iata='{flight_iata}' and "
        f"flight_date='{flight_date}'. The first record is the operating carrier and any "
        "records after it are codeshares of the same flight, so report the first record "
        "and mention the codeshares only if asked."
    )


@mcp.prompt(
    name="plan_airline_flight_lookup",
    description="Generate a concise plan for querying live flights for an airline.",
)
def plan_airline_flight_lookup(
    airline_name: Annotated[str, Field(description="Airline name to query live flights for.")],
    number_of_flights: Annotated[int, Field(description="Number of flights to request.", gt=0)] = 5,
) -> str:
    """Prompt for guiding flight lookup."""
    return (
        f"Use the `flights_with_airline` tool with airline_name='{airline_name}' and "
        f"number_of_flights={number_of_flights}. Return a compact summary including "
        "flight number, departure airport, arrival airport, and current status."
    )


@mcp.prompt(
    name="plan_future_schedule_lookup",
    description=(
        "Generate a plan for querying an airport's scheduled arrival or departure "
        "board on a future date, from tomorrow through about 12 months ahead."
    ),
)
def plan_future_schedule_lookup(
    airport_iata_code: Annotated[str, Field(description="Airport IATA code (for example: SFO).")],
    date: Annotated[
        str,
        Field(
            description=(
                "Date to query, in YYYY-MM-DD format. Any date from tomorrow through "
                "about 12 months ahead."
            ),
            examples=["2027-03-01"],
        ),
    ],
    schedule_type: Annotated[
        str, Field(description=SCHEDULE_TYPE_DESC)
    ] = "departure",
) -> str:
    """Prompt for future schedule lookup."""
    return (
        "Use the `future_flights_arrival_departure_schedule` tool with "
        f"airport_iata_code='{airport_iata_code}', date='{date}', "
        f"schedule_type='{schedule_type}', airline_iata='', and number_of_flights=5. "
        "Summarize carriers, schedule times, and aircraft types."
    )


@mcp.prompt(
    name="plan_reference_data_lookup",
    description="Generate a plan for exploring airport/airline/route/tax reference data.",
)
def plan_reference_data_lookup(
    data_type: Annotated[
        str, Field(description="Reference data category: airports, airlines, routes, or taxes.")
    ] = "airports",
    search: Annotated[str, Field(description="Optional search term to narrow results.")] = "",
) -> str:
    """Prompt for reference-data lookup."""
    mapping = {
        "airports": "list_airports",
        "airlines": "list_airlines",
        "routes": "list_routes",
        "taxes": "list_taxes",
    }
    tool_name = mapping.get(data_type.lower(), "list_airports")
    return (
        f"Use `{tool_name}` with limit=10, offset=0, search='{search}'. "
        "If results are empty, broaden the query and retry once with an empty search."
    )


@mcp.resource(
    "aviationstack://meta/server",
    name="server_metadata",
    description="Static metadata about this Aviationstack MCP server.",
    mime_type="application/json",
)
def server_metadata_resource() -> str:
    """Resource containing top-level server metadata."""
    return json.dumps(
        {
            "name": "Aviationstack MCP",
            "api_base_url": API_BASE_URL,
            "required_config_key": "aviationstack_api_key",
            "auth_env_fallbacks": [
                "AVIATION_STACK_API_KEY",
                "AVIATIONSTACK_API_KEY",
                "aviationstack_api_key",
            ],
        },
        indent=2,
    )


@mcp.resource(
    "aviationstack://meta/endpoints",
    name="aviationstack_endpoints",
    description="Available Aviationstack API endpoints used by tools.",
    mime_type="application/json",
)
def aviationstack_endpoints_resource() -> str:
    """Resource listing endpoints used by the server."""
    return json.dumps(
        {
            "flights": "/flights",
            "timetable": "/timetable",
            "future_flights": "/flightsFuture",
            "aircraft_types": "/aircraft_types",
            "airplanes": "/airplanes",
            "countries": "/countries",
            "cities": "/cities",
            "airports": "/airports",
            "airlines": "/airlines",
            "routes": "/routes",
            "taxes": "/taxes",
        },
        indent=2,
    )


@mcp.resource(
    "aviationstack://examples/tool-input/{tool_name}",
    name="tool_input_examples",
    description="Example input payloads for each tool name.",
    mime_type="application/json",
)
def tool_input_examples_resource(tool_name: str) -> str:
    """Resource returning sample payload for a tool."""
    samples = {
        "get_flight_status": {"flight_iata": "AA100", "flight_date": "2026-03-01"},
        "flights_with_airline": {
            "airline_name": "Delta Air Lines",
            "number_of_flights": 5,
            "flight_status": "active",
        },
        "historical_flights_by_date": {
            "flight_date": "2026-03-01",
            "number_of_flights": 5,
            "airline_iata": "DL",
            "dep_iata": "JFK",
            "arr_iata": "LAX",
        },
        "flight_arrival_departure_schedule": {
            "airport_iata_code": "JFK",
            "schedule_type": "departure",
            "airline_name": "Delta Air Lines",
            "number_of_flights": 5,
        },
        "future_flights_arrival_departure_schedule": {
            "airport_iata_code": "SFO",
            "schedule_type": "departure",
            "airline_iata": "UA",
            "date": "2027-03-01",
            "number_of_flights": 5,
        },
        "random_aircraft_type": {"number_of_aircraft": 5},
        "random_airplanes_detailed_info": {"number_of_airplanes": 5},
        "random_countries_detailed_info": {"number_of_countries": 5},
        "random_cities_detailed_info": {"number_of_cities": 5},
        "list_airports": {"limit": 10, "offset": 0, "search": "San"},
        "list_airlines": {"limit": 10, "offset": 0, "search": "Delta"},
        "list_routes": {
            "limit": 10,
            "offset": 0,
            "airline_iata": "DL",
            "dep_iata": "JFK",
            "arr_iata": "LAX",
        },
        "list_taxes": {"limit": 10, "offset": 0, "search": "US"},
    }
    return json.dumps(samples.get(tool_name, {"error": f"Unknown tool '{tool_name}'"}), indent=2)
