import {DataTable, DataTableView} from "@bokehjs/models/widgets/tables/data_table"

class EventTypeTableView extends DataTableView {
    override render(): void {
        super.render()
        this.wrapper_el.addEventListener(
            "click",
            (event) => {
                const target = event.target
                if (!(target instanceof Element) || target.closest("input, label")) return
                const checkbox = target
                    .closest(".slick-row")
                    ?.querySelector<HTMLInputElement>("input[type=checkbox]")
                if (checkbox != null) {
                    event.stopPropagation()
                    checkbox.click()
                }
            },
            {capture: true},
        )
    }
}

export class EventTypeTable extends DataTable {
    static __module__ = "venn_ts.event_controls"
    static {
        this.prototype.default_view = EventTypeTableView
    }
}
