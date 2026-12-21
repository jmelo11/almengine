"""Read the terms and allocation shares for newly originated loans."""

from pathlib import Path

from almengine.conventions import Frequency, RateIndex, RepaymentType
from almengine.instrument.rollovertemplate import RolloverTemplate
from almengine.io.configfile import read_config


class TemplateConfigReader:
    """Read rollover templates independently of the models and opening books."""

    @staticmethod
    def read(path: str | Path) -> list[RolloverTemplate]:
        """Convert the templates in a YAML or JSON file to contractual terms."""
        data = read_config(path)
        if data.keys() != {"templates"}:
            raise ValueError(f"{Path(path).name} must contain only the templates section.")
        templates = []
        for item in data["templates"]:
            terms = dict(item)
            terms["rate_index"] = RateIndex(terms["rate_index"])
            terms["repayment_type"] = RepaymentType(terms["repayment_type"])
            terms["payment_frequency"] = Frequency(terms.get("payment_frequency", 1))
            templates.append(RolloverTemplate(**terms))
        return templates
